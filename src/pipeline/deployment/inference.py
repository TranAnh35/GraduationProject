"""Portable inference from an integrity-checked PECT PECT bundle."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch

try:
    from ...data.preprocessing import CanonicalCoordinateTransformer, load_canonical_cscan_from_tdms
    from ...evaluation.metrics import extract_candidates_from_scores
    from ..features import FrozenFeatureMapExtractor
    from ..providers import CoordinateBatchProvider, CoordinateTrace, normalize_with_source_reference
    from ..sizing import FixedSizingReference
    from ..artifacts import project_root
    from ..progress import activity, file_label, model_label, progress, set_context
    from .bundle import load_bundle, load_sizing_feature_encoder
except ImportError:
    from data.preprocessing import CanonicalCoordinateTransformer, load_canonical_cscan_from_tdms
    from evaluation.metrics import extract_candidates_from_scores
    from pipeline.features import FrozenFeatureMapExtractor
    from pipeline.providers import CoordinateBatchProvider, CoordinateTrace, normalize_with_source_reference
    from pipeline.sizing import FixedSizingReference
    from pipeline.artifacts import project_root
    from pipeline.progress import activity, file_label, model_label, progress, set_context
    from .bundle import load_bundle, load_sizing_feature_encoder


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inference_mode(mode: str, variant: str) -> None:
    """Fail closed until a separately verified PECT TTA implementation is enabled."""
    if str(mode) != "offline" or str(variant) != "frozen":
        raise ValueError(
            "PECT bundles currently support only --mode offline --variant frozen; TTA variants are disabled by this profile."
        )


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _load_canonical_input(input_path: Path, transform_csv: Path, expected_transform_sha: str) -> np.ndarray:
    project = project_root().resolve()
    transformer = CanonicalCoordinateTransformer(
        csv_path=transform_csv, project_root=str(project), allow_identity_fallback=False,
    )
    if transformer.csv_sha256 != expected_transform_sha:
        raise ValueError("PECT bundle transform SHA does not match --transform-csv.")
    suffix = input_path.suffix.lower()
    if suffix == ".tdms":
        values = load_canonical_cscan_from_tdms(
            str(input_path), transformer=transformer, normalization="none", allow_identity_fallback=False,
        )
    elif suffix == ".npy":
        values = np.load(input_path, mmap_mode="r", allow_pickle=False)
    elif suffix == ".pt":
        loaded = torch.load(input_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, torch.Tensor):
            values = loaded.detach().cpu().numpy()
        elif isinstance(loaded, dict) and isinstance(loaded.get("canonical_signal"), torch.Tensor):
            values = loaded["canonical_signal"].detach().cpu().numpy()
        else:
            raise ValueError("PECT .pt input must be a tensor or a {'canonical_signal': tensor} mapping.")
    else:
        raise ValueError("PECT predict accepts canonical .npy/.pt arrays or registered raw .tdms scans.")
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (270, 270, 128) or not np.isfinite(values).all():
        raise ValueError(f"PECT canonical input must be finite float [270,270,128]; got {values.shape}.")
    return values


def _direct_feature_map(signal: np.ndarray, model: torch.nn.Module, *, scan_id: str, source_group_id: str,
                        seed: int, device: str, batch_size: int) -> np.ndarray:
    provider = CoordinateBatchProvider(
        role="target_eval", stage="locked_prediction", scan_ids=[scan_id],
        scan_metadata={scan_id: {"specimen": "Unknown"}}, arrays_by_id={scan_id: signal},
        representation="raw_25x128", model_locked=True,
    )
    output = np.empty((270, 270, 128), dtype=np.float32)
    flat = np.arange(270 * 270, dtype=np.int64)
    rows, cols = flat // 270, flat % 270
    model.eval()
    with torch.inference_mode():
        for update, start in enumerate(progress(range(0, flat.size, batch_size), desc="Extract sizing features", unit="batch")):
            end = min(start + batch_size, flat.size)
            trace = CoordinateTrace(
                source_group_id=source_group_id, downstream_seed=int(seed), phase="locked_prediction",
                update=update, scan_ids=tuple(scan_id for _ in range(end - start)),
                rows=tuple(map(int, rows[start:end])), cols=tuple(map(int, cols[start:end])),
            )
            batch = provider.batch(trace, labels=False)
            features = model.forward_features(batch["x"].to(device=device, dtype=torch.float32))
            output.reshape(-1, 128)[start:end] = features.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(output).all():
        raise FloatingPointError("PECT standalone direct sizing features are non-finite.")
    return output


def _probability_map(model: torch.nn.Module, values: np.ndarray, *, representation: str, scan_id: str,
                     source_group_id: str, seed: int, device: str, batch_size: int) -> np.ndarray:
    provider = CoordinateBatchProvider(
        role="target_eval", stage="locked_prediction", scan_ids=[scan_id],
        scan_metadata={scan_id: {"specimen": "Unknown"}}, arrays_by_id={scan_id: values},
        representation=representation, model_locked=True,
    )
    result = np.empty((270, 270), dtype=np.float32)
    flat = np.arange(270 * 270, dtype=np.int64)
    rows, cols = flat // 270, flat % 270
    model.eval()
    with torch.inference_mode():
        for update, start in enumerate(progress(range(0, flat.size, batch_size), desc="Predict scan", unit="batch")):
            end = min(start + batch_size, flat.size)
            trace = CoordinateTrace(
                source_group_id=source_group_id, downstream_seed=int(seed), phase="locked_prediction",
                update=update, scan_ids=tuple(scan_id for _ in range(end - start)),
                rows=tuple(map(int, rows[start:end])), cols=tuple(map(int, cols[start:end])),
            )
            batch = provider.batch(trace, labels=False)
            logits = model(batch["x"].to(device=device, dtype=torch.float32))
            result[rows[start:end], cols[start:end]] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    if not np.isfinite(result).all() or np.any(result < 0) or np.any(result > 1):
        raise FloatingPointError("PECT standalone probability map contains invalid values.")
    return result


def predict_bundle(
    *, bundle_dir: str | Path, input_path: str | Path, output_dir: str | Path,
    transform_csv: str | Path, scan_id: str | None = None, specimen: str | None = None,
    device: str = "cpu", batch_size: int = 256,
) -> dict[str, Any]:
    """Run one full canonical scan and commit a label-free PECT prediction artifact."""
    bundle = Path(bundle_dir).resolve()
    source = Path(input_path).resolve()
    output = Path(output_dir).resolve()
    transform_path = Path(transform_csv).resolve()
    if not bundle.is_dir() or not source.is_file() or not transform_path.is_file():
        raise FileNotFoundError("PECT predict requires a bundle directory, input file, and explicit transform CSV.")
    if batch_size <= 0:
        raise ValueError("PECT inference batch size must be positive.")
    with activity("Load prediction bundle", File=file_label(str(scan_id or source.name))):
        model, manifest = load_bundle(bundle, device=device)
    set_context(Model=model_label(str(manifest["family_id"]), str(manifest["algorithm"])), Device=device)
    source_reference = dict(manifest.get("source_reference") or {})
    expected_transform_sha = str(source_reference.get("transform_sha256") or "")
    if len(expected_transform_sha) != 64:
        raise ValueError("PECT bundle source reference does not bind a transform CSV SHA.")
    with activity("Load and register input"):
        canonical = _load_canonical_input(source, transform_path, expected_transform_sha)
    normalized = normalize_with_source_reference(canonical, source_reference)
    if normalized.shape != canonical.shape or not np.isfinite(normalized).all():
        raise ValueError("PECT source-fixed normalization returned an invalid canonical scan.")

    family = str(manifest["family_id"])
    seed = int(manifest.get("provenance", {}).get("downstream_seed", 42))
    model_state_sha = str(manifest["model_state_sha256"])
    source_group_id = str(manifest.get("provenance", {}).get("source_group_id")
                          or manifest.get("source_reference", {}).get("source_group_id") or "unknown_source_group")
    scan = str(scan_id or source.stem)
    scan_specimen = str(specimen or "Unknown")
    if scan_specimen not in {"Unknown", "Corrosion", "Rivet_v1", "Rivet_v2"}:
        raise ValueError(f"Unsupported PECT specimen metadata: {scan_specimen}")
    representation = "raw_25x128" if family == "direct" else "latent_128"
    feature_map = None
    if family == "direct":
        prediction_values = normalized
    elif family in {"jepa_restricted", "jepa_full"}:
        sizing_encoder = load_sizing_feature_encoder(bundle, device=device)
        if not hasattr(sizing_encoder, "extract_full_cscan"):
            raise ValueError("PECT JEPA bundle did not restore its frozen feature extractor.")
        cohort = "restricted" if family == "jepa_restricted" else "full"
        if manifest.get("sizing_feature_encoder", {}).get("contract", {}).get("cohort") != cohort:
            raise ValueError("PECT bundled frozen feature encoder cohort differs from the model family.")
        feature_map = FrozenFeatureMapExtractor(sizing_encoder, batch_size=512).extract_full_cscan(
            normalized, bg_ref_energy=float(source_reference["bg_energy"]),
        )
        if feature_map.shape != (270, 270, 128) or not np.isfinite(feature_map).all():
            raise FloatingPointError("PECT standalone JEPA feature map is invalid.")
        prediction_values = feature_map
    else:
        raise ValueError(f"Unsupported PECT model family: {family}")

    calibration = dict(manifest.get("calibration") or {})
    if calibration.get("status") != "COMPLETE":
        raise ValueError("PECT bundle lacks a committed source-calibration receipt.")
    pixel_threshold = float(calibration["pixel_threshold"])
    object_threshold = float(calibration["object_threshold"])
    if not np.isfinite(pixel_threshold) or not np.isfinite(object_threshold):
        raise ValueError("PECT bundle calibration thresholds must be finite.")
    started = time.monotonic()
    probability_map = _probability_map(
        model, prediction_values, representation=representation, scan_id=scan,
        source_group_id=source_group_id, seed=seed, device=device, batch_size=batch_size,
    )
    elapsed = time.monotonic() - started
    candidates = extract_candidates_from_scores(probability_map, threshold=0.0, min_separation_px=7, scan_id=scan)
    candidate_rows = [candidate.to_dict() for candidate in candidates]
    sizing_manifest = None
    known_map = None
    sizing_reference = manifest.get("sizing_reference_payload")
    if scan_specimen == "Corrosion":
        if not isinstance(sizing_reference, dict):
            raise ValueError("Corrosion PECT inference requires the fixed sizing reference embedded in the bundle.")
        if family == "direct":
            sizing_encoder = load_sizing_feature_encoder(bundle, device=device)
            feature_map = _direct_feature_map(
                normalized, sizing_encoder, scan_id=scan, source_group_id=source_group_id,
                seed=seed, device=device, batch_size=batch_size,
            )
        sizing = FixedSizingReference.from_manifest(sizing_reference)
        candidate_rows = sizing.predict(feature_map, candidate_rows)
        raw_map, clipped_map = sizing.known_location_maps(feature_map)
        known_map = np.stack([raw_map, clipped_map]).astype(np.float32, copy=False)
        sizing_manifest = sizing.manifest()

    output.mkdir(parents=True, exist_ok=True)
    map_path = output / "probability_map.npy"
    with map_path.open("wb") as stream:
        np.save(stream, probability_map.astype(np.float32, copy=False), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    objects_path = output / "objects.json"
    _atomic_json(objects_path, {"schema_version": "4.0", "candidates": candidate_rows})
    known_path = None
    if known_map is not None:
        known_path = output / "known_location_diameter_maps.npy"
        with known_path.open("wb") as stream:
            np.save(stream, known_map, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
    provenance = dict(manifest.get("provenance") or {})
    result = {
        "schema_version": "4.0", "scope": "STANDALONE", "study_id": provenance.get("study_id", "STANDALONE"),
        "arm_id": provenance.get("arm_id", "standalone"), "source_group_id": source_group_id,
        "family_id": family, "algorithm": str(manifest["algorithm"]), "downstream_seed": seed,
        "scan_id": scan, "specimen": scan_specimen, "target_role": "target_eval",
        "target_raw_sha256": _sha256_file(source), "input_canonical": source.suffix.lower() != ".tdms",
        "transform_sha256": expected_transform_sha, "source_reference_id": source_reference.get("identity"),
        "model_state_sha256": model_state_sha, "source_only_twin_state_sha256": provenance.get("source_only_twin_state_sha256"),
        "bundle_manifest_sha256": _sha256_file(bundle / "manifest.json"),
        "probability_map_path": map_path.name, "probability_map_sha256": _sha256_file(map_path),
        "probability_map_shape": [270, 270], "expected_pixels": 270 * 270,
        "prediction_pixels": int(probability_map.size), "model_locked": True, "prediction_committed": True,
        "decision_threshold": pixel_threshold, "object_threshold": object_threshold,
        "object_threshold_recipe": calibration.get("object_threshold_recipe"),
        "objects_path": objects_path.name, "objects_sha256": _sha256_file(objects_path),
        "candidate_generation": {"method": "local_maximum_nms", "minimum_separation_px": 7,
                                 "threshold_for_retention": 0.0, "below_operating_threshold_retained": True},
        "objects_scored_match_tolerance_px": 15.0, "target_labels_opened": False, "target_labels_scored": False,
        "prediction_seconds": elapsed, "coordinate_provider": "CoordinateBatchProvider/standalone_locked_prediction",
    }
    if sizing_manifest is not None and known_path is not None:
        result.update({
            "sizing_reference": sizing_manifest,
            "known_location_diameter_map_path": known_path.name,
            "known_location_diameter_map_sha256": _sha256_file(known_path),
        })
    manifest_path = output / "prediction_manifest.json"
    _atomic_json(manifest_path, result)
    _atomic_json(output / "prediction_commit.json", {
        "schema_version": "4.0", "manifest_sha256": _sha256_file(manifest_path),
        "probability_map_sha256": result["probability_map_sha256"], "prediction_committed": True,
    })
    return result


__all__ = ["predict_bundle", "validate_inference_mode"]
