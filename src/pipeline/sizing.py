"""Fixed, source-only CAD sizing references for the frozen-JEPA PECT profile."""
from __future__ import annotations

from .progress import progress

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import ndimage


CAD_JITTERS: tuple[tuple[int, int], ...] = (
    (0, 0), (3, 0), (-3, 0), (0, 3), (0, -3),
    (6, 0), (-6, 0), (0, 6), (0, -6),
)
ROI_RADII = (10, 20, 30)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class CADObject:
    physical_object_id: str
    x: float
    y: float
    diameter_mm: float


def corrosion_objects_from_config(config: Mapping[str, Any]) -> tuple[CADObject, ...]:
    """Read physical diameter and stable specimen-local CAD IDs; depth is ignored."""
    features = config.get("features")
    if not isinstance(features, list):
        raise ValueError("Corrosion CAD config must contain a feature list.")
    result: list[CADObject] = []
    seen: set[str] = set()
    for feature in features:
        if not isinstance(feature, Mapping) or str(feature.get("kind", "corrosion")).casefold() != "corrosion":
            continue
        try:
            object_id = f"Corrosion:cad:{int(feature['id']):04d}"
            x, y = float(feature["x"]), float(feature["y"])
            diameter = float(feature["diameter"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Corrosion CAD object requires id, x, y, and physical diameter fields.") from exc
        if object_id in seen or not np.isfinite([x, y, diameter]).all() or diameter <= 0:
            raise ValueError(f"Invalid or duplicated corrosion CAD object: {object_id}.")
        if not (0 <= x < 270 and 0 <= y < 270):
            raise ValueError(f"Corrosion CAD centre lies outside the canonical 270x270 grid: {object_id}.")
        seen.add(object_id)
        result.append(CADObject(object_id, x, y, diameter))
    if not result:
        raise ValueError("Corrosion CAD config has no physical corrosion objects.")
    return tuple(result)


def roi_mean_descriptor(feature_map: np.ndarray, x: float, y: float, radius: int) -> np.ndarray:
    values = np.asarray(feature_map)
    if values.ndim != 3 or values.shape[:2] != (270, 270) or values.shape[2] != 128:
        raise ValueError(f"PECT sizing needs a 270x270x128 reference map, got {values.shape}.")
    if radius not in ROI_RADII or not np.isfinite([x, y]).all():
        raise ValueError("Invalid PECT sizing ROI coordinate or radius.")
    row, col = int(round(y)), int(round(x))
    roi = values[max(0, row - radius):min(270, row + radius + 1),
                 max(0, col - radius):min(270, col + radius + 1)]
    if not roi.size:
        raise ValueError("PECT sizing ROI is empty.")
    descriptor = np.asarray(roi, dtype=np.float64).mean(axis=(0, 1))
    if descriptor.shape != (128,) or not np.isfinite(descriptor).all():
        raise ValueError("PECT sizing ROI descriptor is invalid.")
    return descriptor


def _object_balanced_weights(groups: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(groups, return_counts=True)
    count_by_id = dict(zip(unique.tolist(), counts.tolist()))
    object_weight = len(groups) / max(1, len(unique))
    return np.asarray([object_weight / count_by_id[group] for group in groups], dtype=np.float64)


@dataclass
class FixedSizingReference:
    estimator: Any
    radius: int
    alpha: float
    source_min_mm: float
    source_max_mm: float
    source_median_mm: float
    audit: dict[str, Any]
    feature_state_sha256: str
    family_id: str

    @property
    def reference_id(self) -> str:
        import hashlib
        import json
        identity = {
            "family_id": self.family_id,
            "feature_state_sha256": self.feature_state_sha256,
            "radius": self.radius,
            "alpha": self.alpha,
            "source_min_mm": self.source_min_mm,
            "source_max_mm": self.source_max_mm,
            "audit": self.audit,
        }
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def predict(self, feature_map: np.ndarray, candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not candidates:
            return []
        x = np.stack([roi_mean_descriptor(feature_map, float(row["x"]), float(row["y"]), self.radius)
                      for row in candidates])
        raw = self.estimator.predict(x)
        clipped = np.clip(raw, self.source_min_mm, self.source_max_mm)
        return [dict(candidate, raw_diameter_mm=float(a), diameter_mm=float(b), clipped=bool(a != b))
                for candidate, a, b in zip(candidates, raw, clipped)]

    def known_location_maps(self, feature_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict a dense, label-free diagnostic map for scorer-side CAD sampling."""
        values = np.asarray(feature_map, dtype=np.float32)
        if values.shape != (270, 270, 128) or not np.isfinite(values).all():
            raise ValueError("PECT known-location sizing requires a finite 270x270x128 feature map.")
        side = 2 * self.radius + 1
        numerator = ndimage.uniform_filter(values.astype(np.float64), size=(side, side, 1), mode="constant")
        denominator = ndimage.uniform_filter(np.ones((270, 270), dtype=np.float64), size=side, mode="constant")
        descriptors = numerator / denominator[..., None]
        raw = self.estimator.predict(descriptors.reshape(-1, 128)).reshape(270, 270).astype(np.float32)
        clipped = np.clip(raw, self.source_min_mm, self.source_max_mm).astype(np.float32)
        if not np.isfinite(raw).all() or not np.isfinite(clipped).all():
            raise FloatingPointError("PECT known-location sizing produced non-finite values.")
        return raw, clipped

    def manifest(self) -> dict[str, Any]:
        scaler = self.estimator.named_steps["standardscaler"]
        ridge = self.estimator.named_steps["ridge"]
        return {
            "schema_version": "4.0",
            "recipe_id": "v4_fixed_source_cad_jitter_roi_ridge_v1",
            "reference_id": self.reference_id,
            "family_id": self.family_id,
            "feature_state_sha256": self.feature_state_sha256,
            "radius_pixels": self.radius,
            "ridge_alpha": self.alpha,
            "scaler_mean": scaler.mean_.astype(float).tolist(),
            "scaler_scale": scaler.scale_.astype(float).tolist(),
            "ridge_coef": ridge.coef_.astype(float).tolist(),
            "ridge_intercept": float(ridge.intercept_),
            "source_range_mm": [self.source_min_mm, self.source_max_mm],
            "source_median_mm": self.source_median_mm,
            "audit": self.audit,
            "contains_ground_truth": False,
        }

    @classmethod
    def from_manifest(cls, value: Mapping[str, Any]) -> "FixedSizingReference":
        if value.get("schema_version") != "4.0" or value.get("recipe_id") != "v4_fixed_source_cad_jitter_roi_ridge_v1":
            raise ValueError("Unsupported PECT sizing-reference recipe.")
        if value.get("contains_ground_truth") is not False:
            raise ValueError("A deployable PECT sizing reference must not contain source/target labels.")
        mean = np.asarray(value["scaler_mean"], dtype=np.float64)
        scale = np.asarray(value["scaler_scale"], dtype=np.float64)
        coef = np.asarray(value["ridge_coef"], dtype=np.float64)
        if mean.shape != (128,) or scale.shape != (128,) or coef.shape != (128,) or not np.isfinite([*mean, *scale, *coef]).all():
            raise ValueError("PECT sizing-reference parameter shapes or values are invalid.")
        if np.any(scale <= 0):
            raise ValueError("PECT sizing-reference scaler has a non-positive scale.")
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=float(value["ridge_alpha"])))
        scaler = estimator.named_steps["standardscaler"]
        scaler.mean_, scaler.scale_, scaler.var_, scaler.n_features_in_ = mean, scale, scale**2, 128
        scaler.n_samples_seen_ = 1
        ridge = estimator.named_steps["ridge"]
        ridge.coef_ = coef
        ridge.intercept_ = float(value["ridge_intercept"])
        ridge.n_features_in_ = 128
        low, high = map(float, value["source_range_mm"])
        result = cls(estimator, int(value["radius_pixels"]), float(value["ridge_alpha"]), low, high,
                     float(value["source_median_mm"]), dict(value["audit"]),
                     str(value["feature_state_sha256"]), str(value["family_id"]))
        if result.reference_id != value.get("reference_id"):
            raise ValueError("PECT sizing-reference identity mismatch.")
        return result


def fit_fixed_sizing_reference(
    source_feature_maps: Mapping[str, np.ndarray],
    scan_metadata: Mapping[str, Mapping[str, Any]],
    source_fit_ids: Iterable[str],
    objects: Sequence[CADObject],
    *,
    family_id: str,
    feature_state_sha256: str,
) -> FixedSizingReference:
    """Fit one fixed per-source-group reference using source-fit Corrosion only."""
    ids = tuple(sorted(map(str, source_fit_ids)))
    if not ids or set(ids) - set(scan_metadata):
        raise ValueError("PECT sizing is missing one or more declared S-fit metadata rows.")
    corrosion_ids = tuple(scan_id for scan_id in ids
                          if str(scan_metadata[scan_id].get("specimen")) == "Corrosion")
    if not corrosion_ids or set(corrosion_ids) - set(source_feature_maps):
        raise ValueError("PECT sizing is missing one or more Corrosion S-fit feature maps.")
    if not feature_state_sha256 or family_id not in {"direct", "jepa_restricted", "jepa_full"}:
        raise ValueError("PECT sizing requires an explicit family and feature-state identity.")
    observations: dict[int, list[np.ndarray]] = {radius: [] for radius in ROI_RADII}
    targets: list[float] = []
    groups: list[str] = []
    ledger: list[dict[str, Any]] = []
    expected_object_ids = {obj.physical_object_id for obj in objects}
    for scan_id in corrosion_ids:
        metadata = scan_metadata[scan_id]
        if str(metadata.get("specimen")) != "Corrosion":
            continue
        feature_map = np.asarray(source_feature_maps[scan_id])
        if feature_map.shape != (270, 270, 128) or not np.isfinite(feature_map).all():
            raise ValueError(f"Invalid S-fit feature map for sizing: {scan_id}.")
        before = len(targets)
        skipped = 0
        for obj in objects:
            for dx, dy in CAD_JITTERS:
                x, y = obj.x + dx, obj.y + dy
                if not (0 <= x < 270 and 0 <= y < 270):
                    skipped += 1
                    continue
                for radius in ROI_RADII:
                    observations[radius].append(roi_mean_descriptor(feature_map, x, y, radius))
                targets.append(float(obj.diameter_mm))
                groups.append(obj.physical_object_id)
        ledger.append({"scan_id": scan_id, "specimen": "Corrosion", "source_role": "source_fit",
                       "accepted_observations": len(targets) - before, "skipped_out_of_bounds": skipped})
    y = np.asarray(targets, dtype=np.float64)
    group_array = np.asarray(groups, dtype=str)
    seen_groups = set(group_array.tolist())
    if len(seen_groups) < 2:
        raise ValueError("PECT sizing is NA: fewer than two physical CAD object groups have source support.")
    if seen_groups != expected_object_ids:
        raise ValueError(f"PECT source sizing support does not cover all CAD physical objects: missing={sorted(expected_object_ids-seen_groups)}.")
    folds = list(GroupKFold(n_splits=min(5, len(seen_groups))).split(np.zeros(len(y)), y, groups=group_array))
    trials: list[dict[str, Any]] = []
    for radius in progress(ROI_RADII, desc="Sizing ROI search", unit="radius"):
        x = np.stack(observations[radius])
        for alpha in RIDGE_ALPHAS:
            prediction = np.full(len(y), np.nan, dtype=np.float64)
            fold_rows = []
            for fold, (train, validation) in progress(enumerate(folds), total=len(folds),
                                                       desc=f"Sizing radius={radius} alpha={alpha}", unit="fold"):
                if set(group_array[train]) & set(group_array[validation]):
                    raise AssertionError("Physical corrosion objects crossed PECT sizing CV folds.")
                estimator = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                weights = _object_balanced_weights(group_array[train])
                estimator.fit(x[train], y[train], ridge__sample_weight=weights)
                prediction[validation] = estimator.predict(x[validation])
                fold_rows.append({"fold": fold, "train_object_count": len(set(group_array[train])),
                                  "validation_object_count": len(set(group_array[validation]))})
            if not np.isfinite(prediction).all():
                raise FloatingPointError("PECT sizing CV left non-finite predictions.")
            object_maes = [float(np.mean(np.abs(prediction[group_array == object_id] - y[group_array == object_id])))
                           for object_id in sorted(seen_groups)]
            trials.append({"radius_pixels": radius, "ridge_alpha": alpha,
                           "grouped_cv_macro_object_mae_mm": float(np.mean(object_maes)),
                           "folds": fold_rows})
    selected = min(trials, key=lambda row: (row["grouped_cv_macro_object_mae_mm"], row["radius_pixels"], row["ridge_alpha"]))
    radius, alpha = int(selected["radius_pixels"]), float(selected["ridge_alpha"])
    x_final = np.stack(observations[radius])
    final = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    final.fit(x_final, y, ridge__sample_weight=_object_balanced_weights(group_array))
    audit = {
        "status": "PASS",
        "source_fit_scan_ids": [row["scan_id"] for row in ledger],
        "source_observation_ledger": ledger,
        "physical_object_ids": sorted(seen_groups),
        "physical_object_count": len(seen_groups),
        "offsets_xy_pixels": [list(value) for value in CAD_JITTERS],
        "roi_radii_grid_pixels": list(ROI_RADII),
        "ridge_alpha_grid": list(RIDGE_ALPHAS),
        "cv": "GroupKFold_by_physical_object_max5_equal_object_mae",
        "trials": trials,
        "selected": selected,
        "observation_count": int(len(y)),
        "target_field": "CAD.feature.diameter_mm",
        "depth_used": False,
        "target_labels_accessed": False,
        "source_labels_used": True,
    }
    return FixedSizingReference(final, radius, alpha, float(y.min()), float(y.max()), float(np.median(y)),
                                  audit, feature_state_sha256, family_id)


def score_object_sizing(
    ground_truth: Sequence[CADObject],
    candidates: Sequence[Mapping[str, Any]],
    *,
    operating_threshold: float,
    source_median_mm: float,
    tolerance_mm: Sequence[float] = (0.1, 0.2, 0.5, 1.0, 2.0),
    match_tolerance_px: float = 15.0,
) -> dict[str, Any]:
    """Score committed candidate sizes; misses remain failures in end-to-end denominators."""
    if not np.isfinite([operating_threshold, source_median_mm]).all() or match_tolerance_px <= 0:
        raise ValueError("PECT object scoring needs finite thresholds and a positive matching tolerance.")
    active = [row for row in candidates if float(row["score"]) >= operating_threshold]
    pairs: list[tuple[int, int]] = []
    if ground_truth and active:
        from scipy.optimize import linear_sum_assignment
        cost = np.full((len(ground_truth), len(active)), 1e9, dtype=np.float64)
        for i, obj in enumerate(ground_truth):
            for j, row in enumerate(active):
                distance = float(np.hypot(obj.x - float(row["x"]), obj.y - float(row["y"])))
                if distance <= match_tolerance_px:
                    cost[i, j] = distance
        gi, pj = linear_sum_assignment(cost)
        pairs = [(int(i), int(j)) for i, j in zip(gi, pj) if cost[i, j] < 1e9]
    gt_to_candidate = {i: j for i, j in pairs}
    detected_errors = []
    raw_errors = []
    clipped_errors = []
    successes_detected = {float(delta): 0 for delta in tolerance_mm}
    successes_e2e = {float(delta): 0 for delta in tolerance_mm}
    for index, obj in enumerate(ground_truth):
        candidate_index = gt_to_candidate.get(index)
        if candidate_index is None:
            continue
        row = active[candidate_index]
        raw = row.get("raw_diameter_mm")
        clipped = row.get("diameter_mm")
        if raw is None or clipped is None or not np.isfinite([raw, clipped]).all():
            continue
        raw_errors.append(float(raw) - obj.diameter_mm)
        clipped_errors.append(float(clipped) - obj.diameter_mm)
        error = abs(float(clipped) - obj.diameter_mm)
        detected_errors.append(error)
        for delta in tolerance_mm:
            successes_detected[float(delta)] += int(error <= float(delta))
            successes_e2e[float(delta)] += int(error <= float(delta))
    n_gt = len(ground_truth)
    n_matched = len(detected_errors)

    def metrics(errors: Sequence[float], values: Sequence[float], truths: Sequence[float]) -> dict[str, Any]:
        error_array = np.asarray(errors, dtype=np.float64)
        pred_array = np.asarray(values, dtype=np.float64)
        truth_array = np.asarray(truths, dtype=np.float64)
        if not error_array.size:
            return {"mae_mm": None, "rmse_mm": None, "r2": None, "valid_count": 0}
        mae = float(np.mean(np.abs(error_array)))
        rmse = float(np.sqrt(np.mean(error_array**2)))
        denom = float(np.sum((truth_array - truth_array.mean()) ** 2)) if truth_array.size else 0.0
        r2 = None if len(truth_array) < 2 or denom <= 1e-12 else float(1.0 - np.sum(error_array**2) / denom)
        return {"mae_mm": mae, "rmse_mm": rmse, "r2": r2, "valid_count": int(error_array.size)}

    matched_truth = [ground_truth[i].diameter_mm for i, _ in pairs if i in gt_to_candidate]
    matched_raw = [float(active[j]["raw_diameter_mm"]) for i, j in pairs if i in gt_to_candidate]
    matched_clip = [float(active[j]["diameter_mm"]) for i, j in pairs if i in gt_to_candidate]
    matched_raw_err = [a - b for a, b in zip(matched_raw, matched_truth)]
    matched_clip_err = [a - b for a, b in zip(matched_clip, matched_truth)]
    median_baseline_errors = [abs(obj.diameter_mm - float(source_median_mm)) for obj in ground_truth]
    return {
        "status": "PASS" if n_gt else "NA",
        "reason": None if n_gt else "no_corrosion_ground_truth_objects",
        "sizing_tolerances_mm": [float(value) for value in tolerance_mm],
        "object_match_tolerance_px": float(match_tolerance_px),
        "operating_threshold": float(operating_threshold),
        "n_total_gt_objects": n_gt,
        "n_detected_objects": n_matched,
        "n_missed_objects": n_gt - n_matched,
        "detection_rate": float(n_matched / n_gt) if n_gt else None,
        "coverage": float(n_matched / n_gt) if n_gt else None,
        "detected_only_success_rates": {key: float(value / n_matched) if n_matched else None
                                         for key, value in successes_detected.items()},
        "end_to_end_success_rates": {key: float(value / n_gt) if n_gt else None
                                     for key, value in successes_e2e.items()},
        "raw": metrics(matched_raw_err, matched_raw, matched_truth),
        "clipped": metrics(matched_clip_err, matched_clip, matched_truth),
        "source_median_baseline_mae_mm": float(np.mean(median_baseline_errors)) if n_gt else None,
        "source_median_baseline_mm": float(source_median_mm),
        "clipping_fraction": float(np.mean([bool(active[j].get("clipped", False)) for _, j in pairs])) if pairs else None,
        "candidate_count": len(candidates),
        "operating_candidate_count": len(active),
    }


__all__ = [
    "CAD_JITTERS", "ROI_RADII", "RIDGE_ALPHAS", "CADObject", "FixedSizingReference",
    "corrosion_objects_from_config", "fit_fixed_sizing_reference", "roi_mean_descriptor", "score_object_sizing",
]
