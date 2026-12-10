"""Metadata-only raw inventory for the frozen-JEPA PECT profile."""
from __future__ import annotations

import csv
import hashlib
import itertools
from pathlib import Path
from typing import Any, Dict, List, Mapping

try:
    from ..data.preprocessing import CanonicalCoordinateTransformer, compute_sha256_file
    from ..data.split import extract_file_metadata
except ImportError:
    from data.preprocessing import CanonicalCoordinateTransformer, compute_sha256_file
    from data.split import extract_file_metadata
from .protocols import AXES, SPECIMENS
from .progress import progress


EXPECTED_SCAN_COUNT = 81


def resolve_project_path(value: str, project_root: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(project_root) / path).resolve()


def _raw_files(root: Path) -> List[Path]:
    return sorted(
        (path.resolve() for path in root.rglob("*")
         if path.is_file() and path.suffix.casefold() == ".tdms"
         and not path.name.casefold().endswith("_index.tdms")
         and not any("checkpoint" in part.casefold() for part in path.parts)),
        key=lambda path: path.as_posix().casefold(),
    )


def _validate_transform_csv(path: Path) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "source" not in reader.fieldnames:
            raise ValueError(f"Transform CSV has no source column: {path}")
        sources = [str(row.get("source", "")).strip() for row in reader]
    sources = [source for source in sources if source]
    if not sources:
        raise ValueError(f"Transform CSV has no registered scans: {path}")
    if len(sources) != len(set(sources)):
        raise ValueError(f"Transform CSV contains duplicate source records: {path}")


def build_inventory(
    data_paths: Mapping[str, Any], project_root: str | Path, *, verify_raw_hashes: bool = True,
) -> Dict[str, Any]:
    """Read raw metadata and transforms without opening ground-truth files.

    ``verify_raw_hashes=False`` is for the lightweight, unlocked plan summary
    only. Metadata preflight and every effective lock must use the default.
    """
    root = Path(project_root).resolve()
    raw_root = resolve_project_path(str(data_paths["raw_data_dir"]), root)
    gt_root = resolve_project_path(str(data_paths["gt_dir"]), root)
    transform_path = resolve_project_path(str(data_paths["transform_csv"]), root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Configured raw_data_dir does not exist: {raw_root}")
    if not gt_root.is_dir():
        raise FileNotFoundError(f"Configured gt_dir does not exist: {gt_root}")
    if not transform_path.is_file():
        raise FileNotFoundError(f"Configured transform_csv does not exist: {transform_path}")
    files = _raw_files(raw_root)
    if len(files) != EXPECTED_SCAN_COUNT:
        raise ValueError(f"PECT requires 81 raw TDMS scans; found {len(files)} under {raw_root}.")
    expected_cells = set(itertools.product(AXES["sensor"], SPECIMENS, AXES["waveform"], AXES["liftoff"]))
    seen_cells = set()
    scans: List[Dict[str, Any]] = []
    file_bar = progress(files, desc="Inventory files", unit="file", leave=False)
    for path in file_bar:
        metadata = extract_file_metadata(str(path))
        cell = tuple(metadata[key] for key in ("sensor", "specimen", "waveform", "liftoff"))
        if cell not in expected_cells:
            raise ValueError(f"Unknown PECT factorial metadata {cell} for {path}.")
        if cell in seen_cells:
            raise ValueError(f"Duplicate PECT factorial cell {cell}.")
        seen_cells.add(cell)
        relative = path.relative_to(raw_root).as_posix()
        file_bar.set_postfix_str(relative, refresh=True)
        raw_sha256 = compute_sha256_file(str(path)) if verify_raw_hashes else None
        scans.append({
            "scan_id": relative,
            "relative_path": relative,
            "path": str(path),
            "sha256": raw_sha256,
            "size_bytes": path.stat().st_size,
            "metadata": {key: metadata[key] for key in ("sensor", "specimen", "waveform", "liftoff")},
        })
    if seen_cells != expected_cells:
        raise ValueError(f"PECT factorial inventory incomplete; missing {len(expected_cells - seen_cells)} cells.")

    _validate_transform_csv(transform_path)
    transformer = CanonicalCoordinateTransformer(
        csv_path=str(transform_path), project_root=str(root), allow_identity_fallback=False,
    )
    registration = transformer.audit_coverage([scan["path"] for scan in scans])
    if int(registration.get("matched_files", -1)) != EXPECTED_SCAN_COUNT:
        raise ValueError("Canonical registration coverage must match all 81 raw scans.")
    for scan in scans:
        scan["registration"] = registration["records"][scan["path"]]

    transform_sha = compute_sha256_file(str(transform_path))
    digest = hashlib.sha256()
    for scan in scans:
        digest.update(scan["scan_id"].encode("utf-8"))
        digest.update(str(scan["sha256"] or "UNHASHED").encode("ascii"))
        digest.update(str(scan["size_bytes"]).encode("ascii"))
    digest.update(transform_sha.encode("ascii"))
    return {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "raw_data_dir": str(raw_root),
        "gt_dir": str(gt_root),
        "transform_csv": str(transform_path),
        "transform_csv_sha256": transform_sha,
        "scan_count": len(scans),
        "factorial_cells_expected": EXPECTED_SCAN_COUNT,
        "factorial_cells_unique": len(seen_cells),
        "ground_truth_access": "PATH_EXISTENCE_ONLY_NO_FILES_OPENED",
        "raw_content_hashes_verified": bool(verify_raw_hashes),
        "scans": scans,
        "inventory_fingerprint": digest.hexdigest(),
    }

