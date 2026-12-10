"""Real-data, role-bound PECT scan and batch providers for bounded execution."""
from __future__ import annotations
from .progress import activity, file_label, progress, readable, set_context

from .paths import validate_run_root

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
import tempfile
from typing import Any, Dict, Mapping, Sequence

import numpy as np

try:
    from ..data.preprocessing import CanonicalCoordinateTransformer, load_canonical_cscan_from_tdms
    from ..pipeline.providers import (
        CoordinateBatchProvider, CoordinateSchedule, GridEpochSchedule, FeatureCacheIdentity,
        SourceAnnotationResolver, _fingerprint, fit_source_fixed_reference,
        normalize_with_source_reference,
    )
    from ..pipeline.features import FrozenFeatureMapExtractor, FrozenJEPA, cache_feature_map, load_feature_map, sha256_file
    from .artifacts import atomic_json
except ImportError:
    from data.preprocessing import CanonicalCoordinateTransformer, load_canonical_cscan_from_tdms
    from pipeline.providers import (
        CoordinateBatchProvider, CoordinateSchedule, GridEpochSchedule, FeatureCacheIdentity,
        SourceAnnotationResolver, _fingerprint, fit_source_fixed_reference,
        normalize_with_source_reference,
    )
    from pipeline.features import FrozenFeatureMapExtractor, FrozenJEPA, cache_feature_map, load_feature_map, sha256_file
    from pipeline.artifacts import atomic_json


def _write_npy_atomic(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with Path(temp_name).open("wb") as stream:
            np.save(stream, np.asarray(values, dtype=np.float32), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _cache_array(path: Path, manifest_path: Path, identity: Mapping[str, Any], make_value) -> np.ndarray:
    identity_payload = json.loads(json.dumps(identity, sort_keys=True, ensure_ascii=False))
    if path.exists() or manifest_path.exists():
        if not path.is_file() or not manifest_path.is_file():
            raise ValueError(f"PECT cache data/manifest pair is incomplete: {path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity") != identity_payload or manifest.get("content_sha256") != sha256_file(path):
            raise ValueError(f"PECT cache identity/content mismatch: {path}")
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        values = np.asarray(make_value(), dtype=np.float32)
        if values.shape != (270, 270, 128) or not np.isfinite(values).all():
            raise ValueError(f"PECT canonical cache expects finite 270x270x128 values, found {values.shape}.")
        _write_npy_atomic(path, values)
        atomic_json(manifest_path, {
            "identity": identity_payload,
            "content_sha256": sha256_file(path),
            "shape": list(values.shape),
            "dtype": "float32",
        })
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (270, 270, 128) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError(f"PECT cache array is invalid: {path}")
    return values


class ContextRuntime:
    """Load one exact arm/source-group through role-specific immutable providers."""

    def __init__(
        self,
        config: Any,
        inventory: Mapping[str, Any],
        source_group: Mapping[str, Any],
        arm: Mapping[str, Any] | None,
        *,
        project_root: str | Path,
        campaign_root: str | Path,
        device: str,
        frozen_models: Mapping[str, FrozenJEPA],
    ):
        self.config = config
        self.project_root = Path(project_root).resolve()
        self.campaign_root = Path(campaign_root).resolve()
        self.source_group = dict(source_group)
        self.source_group_id = str(source_group["source_group_id"])
        self.arm = dict(arm or {})
        self.arm_id = str(arm["arm_id"]) if arm is not None else f"source:{self.source_group_id}"
        if arm is not None and arm["source_group_id"] != source_group["source_group_id"]:
            raise ValueError("PECT source-group context does not own the requested arm.")
        validate_run_root(self.campaign_root)
        self.scan_by_id = {str(scan["scan_id"]): scan for scan in inventory["scans"]}
        self.transform_sha256 = str(inventory["transform_csv_sha256"])
        self.transformer = CanonicalCoordinateTransformer(
            csv_path=inventory["transform_csv"],
            project_root=str(self.project_root),
            allow_identity_fallback=False,
        )
        if self.transformer.csv_sha256 != self.transform_sha256:
            raise ValueError("PECT transform CSV changed after inventory/preflight.")
        self.frozen_models = dict(frozen_models)
        self.device = str(device)
        self.source_fit_ids = tuple(sorted(map(str, source_group["source_fit_files"])))
        self.target_adapt_ids = tuple(sorted(map(str, self.arm.get("target_adapt_files", ()))))
        if not self.source_fit_ids or (arm is not None and not self.target_adapt_ids):
            raise ValueError("PECT context requires source-fit roles and arm contexts require target-adapt roles.")
        self._canonical: Dict[str, np.ndarray] = {}
        self._normalized: Dict[str, np.ndarray] = {}
        self._features: Dict[tuple[str, str], np.ndarray] = {}
        self._extractors: Dict[str, FrozenFeatureMapExtractor] = {}
        self._coordinate_feature_cache: OrderedDict[tuple[str, str, str, int, int], np.ndarray] = OrderedDict()
        self._coordinate_feature_cache_limit = 131072
        self.reference = self._load_or_fit_source_reference()
        gt_root = config.resolve_path("gt_dir", self.project_root)
        specimen_set = {str(self.scan_by_id[scan_id]["metadata"]["specimen"]) for scan_id in self.source_fit_ids}
        masks = {
            specimen: np.load(gt_root / {
                "Corrosion": "corrosion/corrosion_gt_mask.npy",
                "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
                "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
            }[specimen], allow_pickle=False)
            for specimen in specimen_set
        }
        self.annotation_resolver = SourceAnnotationResolver(
            self.source_fit_ids,
            source_selection_ids=source_group.get("source_selection_files", ()),
            source_calibration_ids=source_group.get("source_calibration_files", ()),
            scan_metadata={
                scan_id: self.scan_by_id[scan_id]["metadata"]
                for scan_id in (*self.source_fit_ids,
                                *map(str, source_group.get("source_selection_files", ())))
            },
            masks_by_specimen=masks,
        )
        source_masks = [self.annotation_resolver.resolve(scan_id, role="source_fit", purpose="task_training")
                        for scan_id in self.source_fit_ids]
        from .training import source_class_weights
        self.class_weights, self.class_counts = source_class_weights(source_masks, device="cpu")

    def _canonical_signal(self, scan_id: str) -> np.ndarray:
        if scan_id not in self.scan_by_id:
            raise KeyError(f"Unknown PECT scan ID: {scan_id}")
        if scan_id in self._canonical:
            return self._canonical[scan_id]
        scan = self.scan_by_id[scan_id]
        set_context(File=file_label(scan_id, scan["metadata"]))
        raw_sha = str(scan.get("sha256", ""))
        if len(raw_sha) != 64:
            raise ValueError(f"PECT raw scan has no verified SHA256: {scan_id}")
        key = _fingerprint({"raw_sha256": raw_sha, "transform_sha256": self.transform_sha256,
                            "preprocessing": "canonical_cscan_v1"})
        cache_dir = self.campaign_root / "cache" / "canonical"
        path = cache_dir / f"{key}.npy"
        manifest = cache_dir / f"{key}.json"
        with activity("Load and register TDMS"):
            value = _cache_array(path, manifest, {
                "raw_sha256": raw_sha,
                "transform_sha256": self.transform_sha256,
                "preprocessing": "canonical_cscan_v1",
            }, lambda: load_canonical_cscan_from_tdms(
                str(scan["path"]), transformer=self.transformer, normalization="none",
                allow_identity_fallback=False,
            ))
        self._canonical[scan_id] = value
        return value

    def _load_or_fit_source_reference(self) -> Dict[str, Any]:
        records = [{"scan_id": scan_id, "sha256": self.scan_by_id[scan_id]["sha256"], "role": "source_fit"}
                   for scan_id in self.source_fit_ids]
        raw_fp = _fingerprint([(record["scan_id"], record["sha256"]) for record in records])
        identity = _fingerprint({"source_fit_raw_fingerprint": raw_fp,
                                 "transform_sha256": self.transform_sha256,
                                 "recipe": "source-fixed-v1"})
        group_key = _fingerprint({"source_group_id": self.source_group_id})[:20]
        ref_dir = self.campaign_root / "source_groups" / group_key
        path = ref_dir / "source_reference.json"
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("identity") != identity or value.get("source_fit_scan_ids") != list(self.source_fit_ids):
                raise ValueError("Cached PECT source-fixed reference identity mismatch.")
            content = {key: value[key] for key in ("identity", "convention", "scale", "bg_energy",
                                                    "source_fit_scan_ids", "target_values_accessed",
                                                    "raw_fingerprint", "transform_sha256")}
            if value.get("content_sha256") != _fingerprint(content):
                raise ValueError("Cached PECT source-fixed reference content hash mismatch.")
            return value
        value = fit_source_fixed_reference(records, self.transform_sha256,
                                           lambda record: self._canonical_signal(str(record["scan_id"])))
        if value["identity"] != identity:
            raise AssertionError("PECT source reference identity implementation disagreement.")
        value["content_sha256"] = _fingerprint(value)
        atomic_json(path, value)
        return value

    def _normalized_signal(self, scan_id: str) -> np.ndarray:
        if scan_id in self._normalized:
            return self._normalized[scan_id]
        scan = self.scan_by_id[scan_id]
        raw_sha = str(scan["sha256"])
        key = _fingerprint({"raw_sha256": raw_sha, "transform_sha256": self.transform_sha256,
                            "source_reference_id": self.reference["identity"],
                            "recipe": "source-fixed-v1"})
        cache_dir = self.campaign_root / "cache" / "normalized"
        value = _cache_array(cache_dir / f"{key}.npy", cache_dir / f"{key}.json", {
            "raw_sha256": raw_sha,
            "transform_sha256": self.transform_sha256,
            "source_reference_id": self.reference["identity"],
            "recipe": "source-fixed-v1",
        }, lambda: normalize_with_source_reference(self._canonical_signal(scan_id), self.reference))
        self._normalized[scan_id] = value
        return value

    def _feature_map(self, scan_id: str, cohort: str, role: str) -> np.ndarray:
        key = (scan_id, cohort)
        if key in self._features:
            return self._features[key]
        frozen = self.frozen_models.get(cohort)
        if frozen is None:
            raise ValueError(f"No pinned frozen extractor loaded for cohort {cohort}.")
        scan = self.scan_by_id[scan_id]
        identity = FeatureCacheIdentity(
            raw_sha256=str(scan["sha256"]),
            transform_sha256=self.transform_sha256,
            source_reference_id=str(self.reference["identity"]),
            feature_state_sha256=frozen.state_sha256,
            extractor_recipe_sha256=frozen.extractor_recipe_sha256,
            dtype="float32",
            shape=(270, 270, 128),
            coordinate_support="concentric_star_" + "_".join(map(str, frozen.extractor_recipe["star_radii"])) + "_center_first",
            role=role,
            capability="source_label_capability" if role == "source_fit" else "target_input_only",
        )
        cache_root = self.campaign_root / "cache" / "features" / cohort
        map_path = cache_root / f"{identity.key}.npy"
        if map_path.is_file():
            values = load_feature_map(cache_root, identity)
        else:
            extractor = FrozenFeatureMapExtractor(frozen, batch_size=512)
            values = extractor.extract_full_cscan(self._normalized_signal(scan_id), bg_ref_energy=float(self.reference["bg_energy"]))
            cache_feature_map(values, identity, cache_root)
            values = load_feature_map(cache_root, identity)
        self._features[key] = values
        return values

    def arrays_for(self, family: str, role: str) -> Dict[str, np.ndarray]:
        role_ids = {
            "source_fit": self.source_fit_ids,
            "source_calibration": tuple(sorted(map(str, self.source_group.get("source_calibration_files", ())))),
            "source_selection": tuple(sorted(map(str, self.source_group.get("source_selection_files", ())))),
            "target_adapt": self.target_adapt_ids if self.arm else (),
            "target_query": tuple(sorted(map(str, self.arm.get("target_query_files", ())))),
            "target_eval": tuple(sorted(map(str, self.arm.get("target_eval_files", ())))),
        }
        try:
            scan_ids = role_ids[role]
        except KeyError as exc:
            raise ValueError(f"Unsupported PECT provider role: {role}") from exc
        if not scan_ids:
            raise ValueError(f"PECT role {role} is empty for context {self.arm_id}.")
        cohort = "restricted" if family == "jepa_restricted" else "full" if family == "jepa_full" else None
        if family != "direct" and cohort is None:
            raise ValueError(f"Unknown PECT family: {family}")
        cache = self._normalized if family == "direct" else self._features
        keys = {scan_id: scan_id if family == "direct" else (scan_id, cohort) for scan_id in scan_ids}
        values = {scan_id: cache[key] for scan_id, key in keys.items() if key in cache}
        pending = [scan_id for scan_id in scan_ids if scan_id not in values]
        if pending:
            with progress(pending, desc=f"Load {readable(role)}", unit="file", leave=False) as scan_bar:
                for scan_id in scan_bar:
                    scan_bar.set_postfix_str(scan_id, refresh=True)
                    values[scan_id] = (self._normalized_signal(scan_id) if family == "direct"
                                       else self._feature_map(scan_id, cohort, role))
        return {scan_id: values[scan_id] for scan_id in scan_ids}

    def _coordinate_features(self, family: str, role: str, trace: Any) -> np.ndarray:
        cohort = "restricted" if family == "jepa_restricted" else "full" if family == "jepa_full" else None
        if cohort is None or role not in {"source_fit", "target_adapt"}:
            raise ValueError("On-demand frozen features are available only for latent training roles.")
        frozen = self.frozen_models.get(cohort)
        if frozen is None:
            raise ValueError(f"No pinned frozen extractor loaded for cohort {cohort}.")
        extractor = self._extractors.get(cohort)
        if extractor is None:
            extractor = FrozenFeatureMapExtractor(frozen, batch_size=512)
            self._extractors[cohort] = extractor
        output: list[np.ndarray | None] = [None] * len(trace.scan_ids)
        missing_by_scan: Dict[str, Dict[tuple[int, int], list[int]]] = {}
        for index, (scan_id, row, col) in enumerate(zip(trace.scan_ids, trace.rows, trace.cols)):
            key = (family, role, str(scan_id), int(row), int(col))
            cached = self._coordinate_feature_cache.get(key)
            if cached is not None:
                self._coordinate_feature_cache.move_to_end(key)
                output[index] = cached
            else:
                missing_by_scan.setdefault(str(scan_id), {}).setdefault((int(row), int(col)), []).append(index)
        for scan_id, coords in missing_by_scan.items():
            set_context(File=file_label(scan_id, self.scan_by_id[scan_id]["metadata"]))
            positions = list(coords)
            rows = [position[0] for position in positions]
            cols = [position[1] for position in positions]
            features = extractor.extract_coordinates(
                self._normalized_signal(scan_id), rows, cols,
                bg_ref_energy=float(self.reference["bg_energy"]),
            )
            for coordinate, feature in zip(positions, features):
                frozen_feature = np.asarray(feature, dtype=np.float32).copy()
                key = (family, role, scan_id, coordinate[0], coordinate[1])
                self._coordinate_feature_cache[key] = frozen_feature
                self._coordinate_feature_cache.move_to_end(key)
                for index in coords[coordinate]:
                    output[index] = frozen_feature
        if len(self._coordinate_feature_cache) > self._coordinate_feature_cache_limit:
            trim_count = len(self._coordinate_feature_cache) - self._coordinate_feature_cache_limit
            for _ in range(trim_count):
                self._coordinate_feature_cache.popitem(last=False)
        if any(value is None for value in output):
            raise AssertionError("PECT on-demand feature extraction missed a requested coordinate.")
        return np.stack([value for value in output if value is not None]).astype(np.float32, copy=False)

    def provider(
        self, family: str, role: str, stage: str, *, model_locked: bool = False,
        coordinate_only: bool = False,
    ) -> CoordinateBatchProvider:
        role_ids = {
            "source_fit": self.source_fit_ids,
            "source_calibration": tuple(sorted(map(str, self.source_group.get("source_calibration_files", ())))),
            "source_selection": tuple(sorted(map(str, self.source_group.get("source_selection_files", ())))),
            "target_adapt": self.target_adapt_ids if self.arm else (),
            "target_query": tuple(sorted(map(str, self.arm.get("target_query_files", ())))),
            "target_eval": tuple(sorted(map(str, self.arm.get("target_eval_files", ())))),
        }
        try:
            scan_ids = role_ids[role]
        except KeyError as exc:
            raise ValueError(f"Unsupported PECT provider role: {role}") from exc
        if not scan_ids:
            raise ValueError(f"PECT role {role} is empty for context {self.arm_id}.")
        if coordinate_only and family == "direct":
            raise ValueError("Direct raw models do not use latent coordinate extraction.")
        arrays = {} if coordinate_only else self.arrays_for(family, role)
        resolver = self.annotation_resolver if role in {"source_fit", "source_selection"} else None
        metadata = {scan_id: self.scan_by_id[scan_id]["metadata"] for scan_id in scan_ids}
        return CoordinateBatchProvider(
            role=role,
            stage=stage,
            scan_ids=scan_ids,
            scan_metadata=metadata,
            arrays_by_id=arrays,
            representation="raw_25x128" if family == "direct" else "latent_128",
            model_locked=model_locked,
            annotation_resolver=resolver,
            coordinate_feature_loader=(lambda trace: self._coordinate_features(family, role, trace))
            if coordinate_only else None,
        )

    def batch_factory(self, family: str, role: str, stage: str, seed: int, phase: str, batch_size: int,
                      *, grid_stride: int = 0) -> Any:
        scan_ids = self.source_fit_ids if role == "source_fit" else self.target_adapt_ids
        if grid_stride < 0:
            raise ValueError("grid_stride must be non-negative (zero selects legacy random sampling).")
        schedule = CoordinateSchedule(self.source_group_id, int(seed), phase, scan_ids) if grid_stride == 0 else None
        grid_schedule = None
        grid_epoch = 0
        next_update = 1
        # Training reads memory-mapped cached feature maps so methods/seeds reuse
        # each frozen-JEPA embedding instead of re-running the extractor by batch.
        provider = self.provider(family, role, stage)
        def make_batch(update: int) -> Dict[str, Any]:
            nonlocal grid_schedule, grid_epoch, next_update
            sampler_metadata: Dict[str, Any] = {"sampler_epoch": None, "sampler_batch": None,
                                                "sampler_batch_count": None}
            if schedule is not None:
                trace = schedule.draw(update - 1, batch_size)
            else:
                if update <= 0:
                    raise ValueError("Grid batch factory updates are one-based.")
                if update < next_update:
                    # The same factory is shared by sequential DA jobs. A fresh
                    # job restarts at update 1 and therefore resets its schedule.
                    grid_schedule, grid_epoch, next_update = None, 0, 1
                while next_update < update:
                    if grid_schedule is None:
                        grid_schedule = GridEpochSchedule(self.source_group_id, int(seed), phase, scan_ids,
                                                          stride=grid_stride, epoch=grid_epoch)
                    try:
                        grid_schedule.draw(batch_size, next_update - 1)
                    except StopIteration:
                        grid_epoch += 1
                        grid_schedule = GridEpochSchedule(self.source_group_id, int(seed), phase, scan_ids,
                                                          stride=grid_stride, epoch=grid_epoch)
                        grid_schedule.draw(batch_size, next_update - 1)
                    next_update += 1
                if grid_schedule is None:
                    grid_schedule = GridEpochSchedule(self.source_group_id, int(seed), phase, scan_ids,
                                                      stride=grid_stride, epoch=grid_epoch)
                try:
                    trace = grid_schedule.draw(batch_size, update - 1)
                except StopIteration:
                    grid_epoch += 1
                    grid_schedule = GridEpochSchedule(self.source_group_id, int(seed), phase, scan_ids,
                                                      stride=grid_stride, epoch=grid_epoch)
                    trace = grid_schedule.draw(batch_size, update - 1)
                next_update = update + 1
                sampler_metadata = {
                    "sampler_epoch": grid_epoch + 1,
                    "sampler_batch": (grid_schedule.cursor + batch_size - 1) // batch_size,
                    "sampler_batch_count": grid_schedule.batch_count,
                    "sampler_offset": list(grid_schedule.offset),
                }
            if role == "source_fit":
                result = provider.batch(trace, labels=True, label_purpose="task_training")
            else:
                result = provider.batch(trace, labels=False)
            result.update(sampler_metadata)
            return result

        def sampler_state_dict() -> Dict[str, Any]:
            if schedule is not None:
                return {"kind": "random", "schedule": schedule.state_dict()}
            return {"kind": "grid", "grid_epoch": grid_epoch, "next_update": next_update,
                    "schedule": grid_schedule.state_dict() if grid_schedule is not None else None,
                    "stride": grid_stride, "scan_ids": tuple(scan_ids), "phase": phase,
                    "source_group_id": self.source_group_id, "seed": int(seed)}

        def load_sampler_state_dict(state: Mapping[str, Any]) -> None:
            nonlocal grid_schedule, grid_epoch, next_update
            if schedule is not None:
                if state.get("kind") != "random":
                    raise ValueError("Resume sampler kind differs from configured random sampling.")
                schedule.load_state_dict(state["schedule"])
                return
            expected = (grid_stride, tuple(scan_ids), phase, self.source_group_id, int(seed))
            actual = (state.get("stride"), tuple(state.get("scan_ids", ())), state.get("phase"),
                      state.get("source_group_id"), state.get("seed"))
            if state.get("kind") != "grid" or actual != expected:
                raise ValueError("Resume grid sampler identity differs from configured data/phase.")
            grid_epoch = int(state["grid_epoch"])
            next_update = int(state["next_update"])
            saved_schedule = state.get("schedule")
            grid_schedule = None
            if saved_schedule is not None:
                grid_schedule = GridEpochSchedule(self.source_group_id, int(seed), phase, scan_ids,
                                                  stride=grid_stride, epoch=grid_epoch)
                grid_schedule.load_state_dict(saved_schedule)

        make_batch.state_dict = sampler_state_dict
        make_batch.load_state_dict = load_sampler_state_dict
        return make_batch

    def role_fingerprints(self) -> Dict[str, str]:
        arm_fingerprints = self.arm.get("raw_and_transform_fingerprints", {})
        return {
            "source_role_fingerprint": str(self.source_group["source_role_fingerprint"]),
            "role_fingerprint": str(self.arm.get("role_fingerprint", self.source_group["source_role_fingerprint"])),
            "source_reference_id": str(self.reference["identity"]),
            "transform_sha256": self.transform_sha256,
            "source_raw_fingerprint": str(arm_fingerprints.get("source", self.source_group.get("source_raw_sha_fingerprint", ""))),
            "target_raw_fingerprint": str(arm_fingerprints.get("target", "NO_TARGET_ROLE")),
        }

    def release_memory_cache(self) -> None:
        """Drop per-process array/feature maps; content-addressed disk caches remain reusable."""
        self._canonical.clear()
        self._normalized.clear()
        self._features.clear()
        self._coordinate_feature_cache.clear()
        self._extractors.clear()


__all__ = ["ContextRuntime"]


def resolve_source_context(source_groups: Sequence[Mapping[str, Any]], source_group_id: str) -> Mapping[str, Any]:
    """Resolve a source-only job without selecting an arbitrary target arm."""
    matches = [group for group in source_groups if str(group.get("source_group_id")) == str(source_group_id)]
    if len(matches) != 1:
        raise ValueError(f"PECT source context must resolve exactly one source group, found {len(matches)} for {source_group_id}.")
    return matches[0]


def resolve_arm_context(
    arms: Sequence[Mapping[str, Any]], source_groups: Sequence[Mapping[str, Any]], arm_id: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Resolve an explicit arm and its source group with ownership validation."""
    matches = [arm for arm in arms if str(arm.get("arm_id")) == str(arm_id)]
    if len(matches) != 1:
        raise ValueError(f"PECT arm context must resolve exactly one arm, found {len(matches)} for {arm_id}.")
    arm = matches[0]
    group = resolve_source_context(source_groups, str(arm.get("source_group_id", "")))
    if str(arm.get("source_role_fingerprint")) != str(group.get("source_role_fingerprint")):
        raise ValueError("PECT arm source-role identity does not match its source-group contract.")
    return group, arm


__all__.extend(["resolve_source_context", "resolve_arm_context"])
