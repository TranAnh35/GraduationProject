"""Pinned checkpoint and P/S/T exposure auditing for reuse_frozen_jepa_v4."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from .config import PipelineConfig, PipelineConfigError


_INFERRED_RESTRICTED_SCOPE = {
    "sensor": {"Hall_Air_Core", "Hall_Pot_Core"},
    "waveform": {"Square", "Gaussian"},
    "liftoff": {"z1", "z3"},
    "specimen": {"Corrosion", "Rivet_v1"},
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_scope_audit(config: PipelineConfig, project_root: Path) -> Tuple[Path, Dict[str, Any], str]:
    audit_path = Path(config.data["pretraining_scope_audit"]).expanduser()
    if not audit_path.is_absolute():
        audit_path = project_root / audit_path
    audit_path = audit_path.resolve()
    if not audit_path.is_file():
        raise FileNotFoundError(f"Pretraining scope audit not found: {audit_path}")
    with audit_path.open("r", encoding="utf-8-sig") as stream:
        audit = json.load(stream)
    if not isinstance(audit, Mapping) or not isinstance(audit.get("candidates"), list):
        raise PipelineConfigError("Pretraining scope audit must contain a candidates list.")
    return audit_path, dict(audit), sha256_file(audit_path)


def verify_global_pins(config: PipelineConfig) -> Dict[str, Any]:
    """Check registry identity and actual weight bytes; never loads model tensors."""
    configured = config.validate_pins()
    try:
        from evaluation.checkpoint_registry import CheckpointRegistry
    except ImportError:
        from src.evaluation.checkpoint_registry import CheckpointRegistry

    registry = CheckpointRegistry()
    result: Dict[str, Any] = {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "checkpoint_policy": "pinned_per_cohort",
        "pretraining_enabled": False,
        "jepa_trainable": False,
        "cohorts": {},
    }
    for cohort, lock in configured.items():
        metadata = registry.get_candidate(lock["candidate_id"], verify_hash=False)
        path = metadata.resolve_checkpoint_path()
        if not path.is_file():
            raise FileNotFoundError(f"Pinned {cohort} checkpoint is missing: {path}")
        actual_sha = sha256_file(path)
        if actual_sha != lock["sha256"]:
            raise PipelineConfigError(
                f"Pinned {cohort} checkpoint SHA mismatch: expected {lock['sha256']}, found {actual_sha}."
            )
        actual_size = path.stat().st_size
        if actual_size != metadata.size_bytes:
            raise PipelineConfigError(
                f"Pinned {cohort} checkpoint size mismatch: expected {metadata.size_bytes}, found {actual_size}."
            )
        result["cohorts"][cohort] = {
            **lock,
            "path": str(path),
            "sha256_verified": actual_sha,
            "size_bytes": actual_size,
            "status": "PASS",
        }
    result["pin_lock_fingerprint"] = _fingerprint(result["cohorts"])
    return result


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _audit_candidate(audit: Mapping[str, Any], run_dir: str) -> Mapping[str, Any]:
    matches = [entry for entry in audit["candidates"] if str(entry.get("run", "")) == run_dir]
    if len(matches) != 1:
        raise PipelineConfigError(f"Expected exactly one scope-audit record for {run_dir}; found {len(matches)}.")
    return matches[0]


def _manifest_entries(candidate: Mapping[str, Any]) -> List[Tuple[str, str | None]] | None:
    data_manifest = candidate.get("data_manifest")
    if not isinstance(data_manifest, Mapping):
        return None
    entries = data_manifest.get("pretrain_files")
    if not isinstance(entries, list):
        return None
    parsed: List[Tuple[str, str | None]] = []
    for item in entries:
        if isinstance(item, str):
            parsed.append((Path(item.replace("\\", "/")).name.casefold(), None))
        elif isinstance(item, Mapping):
            filename = item.get("path", item.get("name", item.get("file")))
            file_sha = item.get("sha256")
            if not isinstance(filename, str) or not filename:
                raise PipelineConfigError("Historical pretraining manifest contains an entry without a path/name.")
            if file_sha is not None and (not isinstance(file_sha, str) or len(file_sha) != 64):
                raise PipelineConfigError(f"Invalid raw SHA in historical manifest entry {filename}.")
            parsed.append((Path(filename.replace("\\", "/")).name.casefold(), file_sha.lower() if file_sha else None))
        else:
            raise PipelineConfigError("Historical pretraining manifest entries must be strings or objects.")
    names = [name for name, _ in parsed]
    if len(names) != len(set(names)):
        raise PipelineConfigError("Historical pretraining manifest has duplicate basenames; exact resolution is ambiguous.")
    return parsed


def build_pretraining_exposure(
    config: PipelineConfig,
    inventory: Mapping[str, Any],
    roles: Mapping[str, Any],
    project_root: str | Path,
) -> Dict[str, Any]:
    """Preserve exact-manifest evidence and inferred-scope uncertainty per scan."""
    root = Path(project_root).resolve()
    audit_path, audit, audit_sha = _load_scope_audit(config, root)
    raw_scans = inventory.get("scans", [])
    scans_by_name: Dict[str, List[Mapping[str, Any]]] = {}
    scans_by_id: Dict[str, Mapping[str, Any]] = {}
    for scan in raw_scans:
        scan_id = str(scan.get("scan_id", ""))
        if not scan_id or scan_id in scans_by_id:
            raise PipelineConfigError(f"Inventory contains a missing/duplicate scan ID: {scan_id}")
        scans_by_id[scan_id] = scan
        basename = Path(str(scan.get("relative_path", scan_id)).replace("\\", "/")).name.casefold()
        scans_by_name.setdefault(basename, []).append(scan)

    records: List[Dict[str, Any]] = []
    scope_records: Dict[str, Dict[str, Any]] = {}
    selected_cohorts = tuple(config.data["pretrained_models"])
    for cohort in selected_cohorts:
        pin = config.data["pretrained_models"][cohort]
        locked = config.validate_pins()[cohort]
        candidate = _audit_candidate(audit, locked["run_dir"])
        if str(candidate.get("checkpoint_sha256", "")).lower() != pin["sha256"]:
            raise PipelineConfigError(f"Scope audit checkpoint SHA does not match {cohort} pinned SHA.")
        evidence = str(candidate.get("scope_evidence", "UNKNOWN"))
        manifest = _manifest_entries(candidate)
        manifest_by_name: Dict[str, str | None] | None = None
        if cohort == "full" and manifest is not None:
            if len(manifest) != 81:
                raise PipelineConfigError(f"Full pretraining manifest must list 81 files; found {len(manifest)}.")
            manifest_by_name = dict(manifest)
            unresolved, ambiguous = [], []
            for name in manifest_by_name:
                matches = scans_by_name.get(name, [])
                if not matches:
                    unresolved.append(name)
                elif len(matches) != 1:
                    ambiguous.append(name)
            if unresolved or ambiguous:
                raise PipelineConfigError(
                    f"Full manifest resolution failed: unresolved={unresolved[:4]}, ambiguous={ambiguous[:4]}"
                )
            resolved_ids = [scans_by_name[name][0]["scan_id"] for name in manifest_by_name]
            if len(resolved_ids) != 81 or len(set(resolved_ids)) != 81:
                raise PipelineConfigError("Full manifest did not resolve to 81 unique inventory IDs.")
        elif cohort == "full" and evidence == "EXPLICIT_RUN_MANIFEST":
            raise PipelineConfigError("Full scope is marked explicit but no pretrain_files list was supplied.")

        record_id = _fingerprint({
            "cohort": cohort, "candidate_id": locked["candidate_id"],
            "checkpoint_sha256": pin["sha256"], "audit_sha256": audit_sha,
            "scope_evidence": evidence,
        })
        scope_records[cohort] = {
            "pretraining_scope_record_id": record_id,
            "cohort": cohort,
            "candidate_id": locked["candidate_id"],
            "checkpoint_sha256": pin["sha256"],
            "historical_run": locked["run_dir"],
            "scope_evidence": evidence,
            "scope_audit_path": str(audit_path),
            "scope_audit_sha256": audit_sha,
            "manifest_file_count": len(manifest) if manifest is not None else None,
        }

        for scan_id, scan in sorted(scans_by_id.items()):
            metadata = scan["metadata"]
            raw_sha = str(scan.get("sha256", "")) or None
            matched = None
            content_identity: bool | None = None
            if cohort == "restricted":
                within = all(metadata.get(axis) in allowed for axis, allowed in _INFERRED_RESTRICTED_SCOPE.items())
                membership_status = "UNKNOWN_WITHIN_INFERRED_SCOPE" if within else "OUTSIDE_INFERRED_SCOPE"
                reason = (
                    "Historical Base16 scope is inferred from code; exact training-file membership is unproven."
                    if within else
                    "Condition lies outside the inferred Base16 envelope; this is not exact-file-unseen evidence."
                )
                novel = [axis for axis, allowed in _INFERRED_RESTRICTED_SCOPE.items() if metadata.get(axis) not in allowed]
            elif manifest_by_name is not None:
                basename = Path(str(scan.get("relative_path", scan_id)).replace("\\", "/")).name.casefold()
                if basename in manifest_by_name:
                    membership_status = "MANIFEST_MEMBER"
                    matched = True
                    expected_raw_sha = manifest_by_name[basename]
                    content_identity = (raw_sha == expected_raw_sha) if expected_raw_sha else None
                else:
                    membership_status = "MANIFEST_NONMEMBER"
                    matched = False
                reason = "Resolved against the explicit historical pretrain manifest by unique basename."
                novel = []
            else:
                membership_status = "NOT_APPLICABLE"
                reason = "This pinned full checkpoint has no resolved exact-file manifest; no membership claim is made."
                novel = []
            records.append({
                "cohort": cohort,
                "JEPA_SHA": pin["sha256"],
                "historical_run": locked["run_dir"],
                "scope_evidence": evidence,
                "pretraining_scope_record_id": record_id,
                "scan_id": scan_id,
                "current_raw_SHA": raw_sha,
                "historical_manifest_ID_match": matched,
                "pretrain_membership_status": membership_status,
                "pretrain_content_identity_verified": content_identity,
                "novel_levels_relative_to_inferred_scope": novel,
                "evidence_reason": reason,
            })

    by_scan_cohort = {(row["scan_id"], row["cohort"]): row for row in records}
    role_rows: List[Dict[str, Any]] = []
    for arm in roles.get("arms", []):
        for role_key in ("source_fit_files", "source_selection_files", "source_calibration_files",
                         "target_adapt_files", "target_query_files", "target_eval_files", "out_of_arm_files"):
            for scan_id in arm.get(role_key, []):
                for cohort in selected_cohorts:
                    exposure = by_scan_cohort[(scan_id, cohort)]
                    role_rows.append({
                        "study_id": arm["study_id"], "arm_id": arm["arm_id"],
                        "source_group_id": arm["source_group_id"], "role": role_key.removesuffix("_files"),
                        "scan_id": scan_id, "cohort": cohort,
                        "pretraining_scope_record_id": exposure["pretraining_scope_record_id"],
                        "pretrain_membership_status": exposure["pretrain_membership_status"],
                        "pretrain_content_identity_verified": exposure["pretrain_content_identity_verified"],
                    })
    return {
        "schema_version": "4.0",
        "scope_records": scope_records,
        "by_scan": records,
        "by_arm_role": role_rows,
        "exposure_fingerprint": _fingerprint(records),
    }


def write_exposure_tables(exposure: Mapping[str, Any], output_dir: str | Path) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _write_csv(root / "pretraining_exposure_by_scan.csv", exposure["by_scan"])
    _write_csv(root / "exposure_by_arm_role.csv", exposure["by_arm_role"])


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})

