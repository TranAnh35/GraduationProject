"""Role-aware, coordinate-matched providers for direct and frozen-JEPA PECT.

The module has no dependency on V3 arm aliases or source-selection locks.
Target providers return features only; annotations are resolved through an
explicit source-role capability.
"""
from __future__ import annotations
from .progress import progress

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import torch

try:
    from ..data.topologies import get_spatial_topology_offsets
except ImportError:
    from data.topologies import get_spatial_topology_offsets


SCHEMA_VERSION = "4.0"
SAMPLER_VERSION = "v4-coordinate-hash-v1"
_GT_FILES = {
    "Corrosion": "corrosion/corrosion_gt_mask.npy",
    "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
    "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
}


class DataAccessError(PermissionError):
    """Raised when a stage requests data outside its role capability."""


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("\x1f".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


@dataclass(frozen=True)
class CoordinateTrace:
    source_group_id: str
    downstream_seed: int
    phase: str
    update: int
    scan_ids: Tuple[str, ...]
    rows: Tuple[int, ...]
    cols: Tuple[int, ...]
    sampler_version: str = SAMPLER_VERSION

    def __post_init__(self) -> None:
        if not self.source_group_id or self.downstream_seed < 0 or self.update < 0:
            raise ValueError("Invalid PECT coordinate trace identity.")
        if not self.scan_ids or len(self.scan_ids) != len(self.rows) or len(self.rows) != len(self.cols):
            raise ValueError("Coordinate trace fields must have the same non-zero batch length.")
        if any(not (0 <= row < 270 and 0 <= col < 270) for row, col in zip(self.rows, self.cols)):
            raise ValueError("Coordinate trace contains out-of-grid pixels.")

    @property
    def fingerprint(self) -> str:
        return _fingerprint({
            "source_group_id": self.source_group_id, "downstream_seed": self.downstream_seed,
            "phase": self.phase, "update": self.update, "scan_ids": self.scan_ids,
            "rows": self.rows, "cols": self.cols, "sampler_version": self.sampler_version,
        })


class CoordinateSchedule:
    """Produces reproducible source/target coordinate draws independent of model arm."""

    def __init__(self, source_group_id: str, downstream_seed: int, phase: str, scan_ids: Sequence[str]):
        ordered = tuple(sorted(str(scan_id) for scan_id in scan_ids))
        if not source_group_id or not ordered or len(ordered) != len(set(ordered)):
            raise ValueError("CoordinateSchedule requires an ID and unique non-empty scan IDs.")
        if isinstance(downstream_seed, bool) or int(downstream_seed) < 0:
            raise ValueError("downstream_seed must be a non-negative integer.")
        if not phase:
            raise ValueError("CoordinateSchedule phase must be explicit.")
        self.source_group_id = str(source_group_id)
        self.downstream_seed = int(downstream_seed)
        self.phase = str(phase)
        self.scan_ids = ordered
        self._identity = _fingerprint({
            "source_group_id": self.source_group_id, "downstream_seed": self.downstream_seed,
            "phase": self.phase, "scan_ids": ordered, "sampler_version": SAMPLER_VERSION,
        })
        self.last_update = -1

    def draw(self, update: int, batch_size: int) -> CoordinateTrace:
        if isinstance(update, bool) or int(update) < 0 or batch_size <= 0:
            raise ValueError("update must be non-negative and batch_size positive.")
        update = int(update)
        rng = np.random.default_rng(_stable_seed(self.source_group_id, self.downstream_seed, self.phase, update, SAMPLER_VERSION))
        indexes = rng.integers(0, len(self.scan_ids), size=int(batch_size))
        rows = rng.integers(0, 270, size=int(batch_size))
        cols = rng.integers(0, 270, size=int(batch_size))
        self.last_update = max(self.last_update, update)
        return CoordinateTrace(
            source_group_id=self.source_group_id,
            downstream_seed=self.downstream_seed,
            phase=self.phase,
            update=update,
            scan_ids=tuple(self.scan_ids[int(index)] for index in indexes),
            rows=tuple(int(value) for value in rows),
            cols=tuple(int(value) for value in cols),
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "sampler_version": SAMPLER_VERSION, "schedule_identity": self._identity,
            "source_group_id": self.source_group_id, "downstream_seed": self.downstream_seed,
            "phase": self.phase, "scan_ids": self.scan_ids, "last_update": self.last_update,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("sampler_version") != SAMPLER_VERSION or state.get("schedule_identity") != self._identity:
            raise ValueError("Cannot resume a PECT coordinate schedule after source role/seed/phase changed.")
        last = int(state.get("last_update", -1))
        if last < -1:
            raise ValueError("Invalid coordinate schedule cursor.")
        self.last_update = last


class GridEpochSchedule:
    """Deterministic no-replacement coordinate batches for one complete grid epoch."""

    def __init__(self, source_group_id: str, downstream_seed: int, phase: str,
                 scan_ids: Sequence[str], *, stride: int = 1, epoch: int = 0):
        ids = tuple(sorted(map(str, scan_ids)))
        if not ids or len(ids) != len(set(ids)) or stride <= 0 or epoch < 0:
            raise ValueError("Grid epoch schedule needs unique scans, positive stride and non-negative epoch.")
        self.source_group_id, self.downstream_seed = str(source_group_id), int(downstream_seed)
        self.phase, self.scan_ids, self.stride, self.epoch = str(phase), ids, int(stride), int(epoch)
        offsets = [(row, col) for row in range(stride) for col in range(stride)]
        self.offset = offsets[epoch % len(offsets)]
        self._rows = len(range(self.offset[0], 270, stride))
        self._cols = len(range(self.offset[1], 270, stride))
        self._per_scan = self._rows * self._cols
        rng = np.random.default_rng(_stable_seed(source_group_id, downstream_seed, phase, epoch, "grid_epoch_v1"))
        self._order = rng.permutation(len(ids) * self._per_scan)
        self.cursor = 0

    @property
    def sample_count(self) -> int:
        return len(self._order)

    @property
    def batch_count(self) -> int:
        return (self.sample_count + self._batch_size - 1) // self._batch_size if hasattr(self, "_batch_size") else 0

    def draw(self, batch_size: int, update: int) -> CoordinateTrace:
        if batch_size <= 0 or self.cursor >= self.sample_count:
            raise StopIteration("Grid epoch is complete.")
        self._batch_size = int(batch_size)
        indices = self._order[self.cursor:self.cursor + batch_size]
        self.cursor += len(indices)
        scan_indices = indices // self._per_scan
        local = indices % self._per_scan
        rows = self.offset[0] + (local // self._cols) * self.stride
        cols = self.offset[1] + (local % self._cols) * self.stride
        return CoordinateTrace(
            self.source_group_id, self.downstream_seed, self.phase, int(update),
            tuple(self.scan_ids[int(i)] for i in scan_indices), tuple(map(int, rows)),
            tuple(map(int, cols)), sampler_version="grid_epoch_v1",
        )

    def state_dict(self) -> Dict[str, Any]:
        return {"sampler_version": "grid_epoch_v1", "source_group_id": self.source_group_id,
                "downstream_seed": self.downstream_seed, "phase": self.phase, "scan_ids": self.scan_ids,
                "stride": self.stride, "epoch": self.epoch, "offset": self.offset, "cursor": self.cursor}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        expected = (self.source_group_id, self.downstream_seed, self.phase, self.scan_ids,
                    self.stride, self.epoch, self.offset)
        actual = (state.get("source_group_id"), state.get("downstream_seed"), state.get("phase"),
                  tuple(state.get("scan_ids", ())), state.get("stride"), state.get("epoch"),
                  tuple(state.get("offset", ())))
        cursor = int(state.get("cursor", -1))
        if state.get("sampler_version") != "grid_epoch_v1" or actual != expected or not 0 <= cursor <= self.sample_count:
            raise ValueError("Grid sampler resume identity/cursor mismatch.")
        self.cursor = cursor


def grid_epoch_update_count(scan_count: int, stride: int, batch_size: int, epochs: int) -> int:
    """Exact optimizer-step budget for complete, offset-rotated grid epochs."""
    if min(scan_count, stride, batch_size, epochs) <= 0:
        raise ValueError("Grid budget needs positive scan_count, stride, batch_size and epochs.")
    total = 0
    for epoch in range(epochs):
        row_offset, col_offset = (epoch % (stride * stride)) // stride, epoch % stride
        rows = len(range(row_offset, 270, stride))
        cols = len(range(col_offset, 270, stride))
        samples = scan_count * rows * cols
        total += (samples + batch_size - 1) // batch_size
    return total


def grid_schedule_sample_count(scan_count: int, stride: int, batch_size: int, updates: int) -> int:
    """Count actual samples, including short final batches and target cycling."""
    if scan_count <= 0 or not 1 <= stride <= 270 or batch_size <= 0 or updates < 0:
        raise ValueError("Invalid grid sample-count budget.")
    total, epoch, remaining = 0, 0, int(updates)
    while remaining:
        offset = epoch % (stride * stride)
        samples = scan_count * len(range(offset // stride, 270, stride)) * len(range(offset % stride, 270, stride))
        batches = (samples + batch_size - 1) // batch_size
        used = min(remaining, batches)
        total += min(samples, used * batch_size)
        remaining -= used
        epoch += 1
    return total


def derive_rng_seed(source_group_id: str, downstream_seed: int, namespace: str, update: int = 0) -> int:
    """Derive isolated task/target/domain RNG streams without arm/family/cohort terms."""
    if namespace not in {"source_task", "target_forward", "domain_head"}:
        raise ValueError(f"Unknown PECT RNG namespace: {namespace}")
    return _stable_seed(source_group_id, int(downstream_seed), namespace, int(update))


def validate_stage_access(role: str, stage: str, *, model_locked: bool = False) -> None:
    """Fail closed for feature extraction outside the stage/role access table."""
    if role in {"source_fit", "source_selection", "source_calibration"}:
        if stage not in {"source_reference", "source_warmup", "source_continuation", "source_diagnostics", "source_validation", "source_calibration", "sizing_reference"}:
            raise DataAccessError(f"Role {role} is not available to stage {stage}.")
        return
    if role == "target_adapt":
        if stage not in {"da_continuation", "target_adapt_feature_extraction"}:
            raise DataAccessError(f"T-adapt features are not available to stage {stage}.")
        return
    if role in {"target_query", "target_eval"}:
        if stage != "locked_prediction" or not model_locked:
            raise DataAccessError(f"{role} inputs are available only after the model lock at locked_prediction.")
        return
    if role == "out_of_arm":
        raise DataAccessError("Out-of-arm acquisitions are metadata-only in the core profile.")
    raise DataAccessError(f"Unknown PECT role: {role}")


class SourceAnnotationResolver:
    """Lazy annotation resolver backed only by explicit source role IDs."""

    def __init__(
        self,
        source_fit_ids: Iterable[str],
        source_selection_ids: Iterable[str] = (),
        source_calibration_ids: Iterable[str] = (),
        scan_metadata: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        gt_root: str | Path | None = None,
        masks_by_specimen: Mapping[str, np.ndarray] | None = None,
    ):
        self.source_fit_ids = frozenset(map(str, source_fit_ids))
        self.source_selection_ids = frozenset(map(str, source_selection_ids))
        self.source_calibration_ids = frozenset(map(str, source_calibration_ids))
        self.scan_metadata = dict(scan_metadata or {})
        self.gt_root = Path(gt_root) if gt_root is not None else None
        self._masks = {key: np.asarray(value) for key, value in (masks_by_specimen or {}).items()}
        self._loaded: Dict[str, np.ndarray] = {}
        role_sets = (self.source_fit_ids, self.source_selection_ids, self.source_calibration_ids)
        if any(role_sets[i] & role_sets[j] for i in range(len(role_sets)) for j in range(i + 1, len(role_sets))):
            raise ValueError("Source annotation role capabilities overlap.")

    def resolve(self, scan_id: str, *, role: str, purpose: str) -> np.ndarray:
        scan_id = str(scan_id)
        if role == "source_fit" and scan_id in self.source_fit_ids and purpose in {"task_training", "source_diagnostic", "sizing_reference"}:
            pass
        elif role == "source_selection" and scan_id in self.source_selection_ids and purpose in {"source_diagnostic", "checkpoint_selection"}:
            pass
        else:
            raise DataAccessError(f"Annotation access denied for role={role}, purpose={purpose}, scan_id={scan_id}.")
        if scan_id in self._loaded:
            return self._loaded[scan_id]
        try:
            specimen = str(self.scan_metadata[scan_id]["specimen"])
        except KeyError as exc:
            raise DataAccessError(f"No source-role specimen metadata for {scan_id}.") from exc
        if specimen in self._masks:
            mask = self._masks[specimen]
        else:
            rel = _GT_FILES.get(specimen)
            if self.gt_root is None or rel is None:
                raise ValueError(f"No annotation file configured for source specimen {specimen}.")
            mask = np.load(self.gt_root / rel, allow_pickle=False)
        mask = np.asarray(mask)
        if mask.shape != (270, 270):
            raise ValueError(f"Source annotation for {specimen} must have shape 270x270, found {mask.shape}.")
        self._loaded[scan_id] = mask
        return mask

    def resolve_target(self, scan_id: str) -> np.ndarray:
        raise DataAccessError(f"Target annotation resolver is forbidden (scan_id={scan_id}).")


@dataclass(frozen=True)
class FeatureCacheIdentity:
    raw_sha256: str
    transform_sha256: str
    source_reference_id: str
    feature_state_sha256: str
    extractor_recipe_sha256: str
    dtype: str
    shape: Tuple[int, ...]
    coordinate_support: str
    role: str
    capability: str

    def __post_init__(self) -> None:
        for field_name in ("raw_sha256", "transform_sha256", "source_reference_id", "feature_state_sha256", "extractor_recipe_sha256"):
            value = getattr(self, field_name)
            if not value:
                raise ValueError(f"Cache identity requires {field_name}.")
        if self.role not in {"source_fit", "source_selection", "source_calibration", "target_adapt", "target_query", "target_eval"}:
            raise ValueError(f"Unsupported role in cache identity: {self.role}.")

    @property
    def content_identity(self) -> Dict[str, Any]:
        # Provider roles control access, not the numerical frozen embedding.
        return {key: value for key, value in self.__dict__.items() if key not in {"role", "capability"}}

    @property
    def key(self) -> str:
        return _fingerprint(self.content_identity)


def _reflect(indices: np.ndarray, size: int) -> np.ndarray:
    result = np.asarray(indices, dtype=np.int64).copy()
    result[result < 0] *= -1
    high = result >= size
    result[high] = 2 * size - 2 - result[high]
    if np.any((result < 0) | (result >= size)):
        raise ValueError("Probe topology exceeds one-reflection boundary support.")
    return result


class CoordinateBatchProvider:
    """Read either raw 25-probe patches or latent 128D values at one shared trace."""

    def __init__(
        self,
        *,
        role: str,
        stage: str,
        scan_ids: Sequence[str],
        scan_metadata: Mapping[str, Mapping[str, Any]],
        arrays_by_id: Mapping[str, np.ndarray],
        representation: str,
        model_locked: bool = False,
        annotation_resolver: SourceAnnotationResolver | None = None,
        coordinate_feature_loader: Callable[[CoordinateTrace], np.ndarray] | None = None,
    ):
        validate_stage_access(role, stage, model_locked=model_locked)
        self.role = role
        self.stage = stage
        self.scan_ids = frozenset(map(str, scan_ids))
        if not self.scan_ids or len(self.scan_ids) != len(scan_ids):
            raise ValueError("Batch provider needs unique, non-empty role scan IDs.")
        if not self.scan_ids.issubset(arrays_by_id) and coordinate_feature_loader is None:
            raise ValueError("Batch provider is missing one or more role arrays.")
        if representation not in {"raw_25x128", "latent_128"}:
            raise ValueError(f"Unsupported PECT batch representation: {representation}")
        self.representation = representation
        self.arrays = {scan_id: np.asarray(arrays_by_id[scan_id])
                       for scan_id in self.scan_ids if scan_id in arrays_by_id}
        self.coordinate_feature_loader = coordinate_feature_loader
        if coordinate_feature_loader is not None and representation != "latent_128":
            raise ValueError("On-demand coordinate feature loading is reserved for latent_128 providers.")
        self.scan_metadata = scan_metadata
        self.annotation_resolver = annotation_resolver
        for scan_id, array in self.arrays.items():
            expected = (270, 270, 128)
            if array.shape != expected or not np.isfinite(array).all():
                raise ValueError(f"Invalid {representation} map for {scan_id}: shape={array.shape}.")
        self.offsets = get_spatial_topology_offsets("concentric_star", star_radii=(2, 4, 7), grid_size=5)
        if self.offsets.shape != (25, 2) or tuple(self.offsets[0]) != (0, 0):
            raise AssertionError("PECT raw patch topology must have centre-first 25-probe support.")

    def batch(self, trace: CoordinateTrace, *, labels: bool = False, label_purpose: str = "task_training") -> Dict[str, Any]:
        if trace.source_group_id == "" or any(scan_id not in self.scan_ids for scan_id in trace.scan_ids):
            raise DataAccessError("Coordinate trace contains a scan outside this provider's role view.")
        if labels:
            source_fit_label_purposes = {"task_training", "source_diagnostic", "sizing_reference"}
            selection_label_purposes = {"source_diagnostic", "checkpoint_selection"}
            fit_allowed = (self.role == "source_fit" and label_purpose in source_fit_label_purposes)
            selection_allowed = (self.role == "source_selection"
                                 and self.stage in {"source_diagnostics", "source_validation"}
                                 and label_purpose in selection_label_purposes)
            if not (fit_allowed or selection_allowed):
                raise DataAccessError(
                    f"Labels are forbidden for provider role={self.role}, stage={self.stage}, purpose={label_purpose}."
                )
        if self.coordinate_feature_loader is not None:
            features = np.asarray(self.coordinate_feature_loader(trace), dtype=np.float32)
            if features.shape != (len(trace.scan_ids), 128) or not np.isfinite(features).all():
                raise ValueError("On-demand latent provider returned invalid coordinate features.")
            x = torch.from_numpy(features.copy())
        else:
            values = []
            for scan_id, row, col in zip(trace.scan_ids, trace.rows, trace.cols):
                array = self.arrays[scan_id]
                if self.representation == "latent_128":
                    values.append(np.asarray(array[row, col], dtype=np.float32))
                else:
                    rows = _reflect(row + self.offsets[:, 0], 270)
                    cols = _reflect(col + self.offsets[:, 1], 270)
                    values.append(np.asarray(array[rows, cols], dtype=np.float32))
            x = torch.from_numpy(np.stack(values, axis=0).copy())
        result: Dict[str, Any] = {"x": x, "coordinate_trace_fingerprint": trace.fingerprint}
        if labels:
            if self.annotation_resolver is None:
                raise DataAccessError("Source labels were requested without a source annotation capability.")
            ys = []
            for scan_id, row, col in zip(trace.scan_ids, trace.rows, trace.cols):
                mask = self.annotation_resolver.resolve(scan_id, role=self.role, purpose=label_purpose)
                ys.append(int(mask[row, col] > 0))
            result["y"] = torch.tensor(ys, dtype=torch.long)
        return result


def assert_coordinate_match(raw: Mapping[str, Any], latent: Mapping[str, Any]) -> None:
    if raw.get("coordinate_trace_fingerprint") != latent.get("coordinate_trace_fingerprint"):
        raise AssertionError("Raw and latent feature providers did not consume the same coordinate trace.")
    raw_has_labels, latent_has_labels = "y" in raw, "y" in latent
    if raw_has_labels != latent_has_labels:
        raise AssertionError("Raw and latent views disagree about source-label availability.")
    if raw_has_labels and not np.array_equal(raw["y"].detach().cpu().numpy(), latent["y"].detach().cpu().numpy()):
        raise AssertionError("Raw and latent providers returned different labels for matching coordinates.")


def fit_source_fixed_reference(
    source_fit_records: Sequence[Mapping[str, Any]],
    transform_sha256: str,
    scan_loader: Callable[[Mapping[str, Any]], np.ndarray],
) -> Dict[str, Any]:
    """Fit source-fixed-v1 from S-fit records only; target values are not an argument."""
    if not source_fit_records or not transform_sha256:
        raise ValueError("Source reference requires S-fit records and a transform SHA256.")
    if any(record.get("role") != "source_fit" for record in source_fit_records):
        raise DataAccessError("Source-fixed normalization accepts source_fit records only.")
    ids = [str(record.get("scan_id", "")) for record in source_fit_records]
    if any(not scan_id for scan_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("S-fit records must have unique scan IDs.")
    peaks, backgrounds = [], []
    scan_bar = progress(sorted(source_fit_records, key=lambda item: str(item["scan_id"])),
                        desc="Prepare source normalization", unit="scan", leave=False)
    for record in scan_bar:
        scan_bar.set_postfix_str(str(record["scan_id"]), refresh=True)
        cscan = np.asarray(scan_loader(record), dtype=np.float32)
        if cscan.ndim != 3 or cscan.shape[-1] != 128 or not np.isfinite(cscan).all():
            raise ValueError(f"Source reference scan {record['scan_id']} has invalid canonical signal values.")
        peaks.append(float(np.max(np.abs(cscan))))
        corners = np.stack([cscan[0:5, 0:5], cscan[0:5, -5:], cscan[-5:, 0:5], cscan[-5:, -5:]], axis=0)
        ref = np.median(corners, axis=0).reshape(-1, cscan.shape[-1])
        backgrounds.append(float(np.median(ref.std(axis=-1) ** 2)))
    scale = float(np.median(peaks))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Source-fixed-v1 peak scale must be finite and positive.")
    raw_fingerprint = _fingerprint([
        (str(record["scan_id"]), str(record.get("sha256", "")))
        for record in sorted(source_fit_records, key=lambda item: str(item["scan_id"]))
    ])
    identity = _fingerprint({"source_fit_raw_fingerprint": raw_fingerprint,
                             "transform_sha256": transform_sha256, "recipe": "source-fixed-v1"})
    return {
        "identity": identity, "convention": "source-fixed-v1", "scale": scale,
        "bg_energy": float(np.median(backgrounds)) / (scale * scale),
        "source_fit_scan_ids": sorted(ids), "target_values_accessed": False,
        "raw_fingerprint": raw_fingerprint, "transform_sha256": transform_sha256,
    }


def normalize_with_source_reference(cscan: np.ndarray, reference: Mapping[str, Any]) -> np.ndarray:
    scale = float(reference["scale"])
    if not np.isfinite(scale) or scale <= 0 or reference.get("convention") != "source-fixed-v1":
        raise ValueError("Invalid serialized PECT source reference.")
    result = np.asarray(cscan, dtype=np.float32) / scale
    if result.shape != (270, 270, 128) or not np.isfinite(result).all():
        raise ValueError("Normalized C-scan must be finite canonical 270x270x128.")
    return result

