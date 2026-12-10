"""Deterministic A18/B7 file-role construction for reuse_frozen_jepa_v4."""
from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


AXES: Dict[str, Tuple[str, ...]] = {
    "sensor": ("Hall_Air_Core", "Hall_Pot_Core", "TMR"),
    "waveform": ("Square", "Gaussian", "Chirp"),
    "liftoff": ("z1", "z2", "z3"),
}
SPECIMENS = ("Corrosion", "Rivet_v1", "Rivet_v2")
NUISANCE_AXES = {
    "sensor": ("waveform", "liftoff"),
    "waveform": ("sensor", "liftoff"),
    "liftoff": ("sensor", "waveform"),
}

# (axis, specimen) -> (selection nuisance tuple, calibration nuisance tuple)
_HOLDOUT_BLOCKS: Dict[Tuple[str, str], Tuple[Tuple[str, str], Tuple[str, str]]] = {
    ("sensor", "Corrosion"): (("Square", "z1"), ("Square", "z2")),
    ("sensor", "Rivet_v1"): (("Gaussian", "z2"), ("Gaussian", "z3")),
    ("sensor", "Rivet_v2"): (("Chirp", "z3"), ("Chirp", "z1")),
    ("waveform", "Corrosion"): (("Hall_Pot_Core", "z2"), ("Hall_Pot_Core", "z3")),
    ("waveform", "Rivet_v1"): (("TMR", "z3"), ("TMR", "z1")),
    ("waveform", "Rivet_v2"): (("Hall_Air_Core", "z1"), ("Hall_Air_Core", "z2")),
    ("liftoff", "Corrosion"): (("TMR", "Chirp"), ("TMR", "Square")),
    ("liftoff", "Rivet_v1"): (("Hall_Air_Core", "Square"), ("Hall_Air_Core", "Gaussian")),
    ("liftoff", "Rivet_v2"): (("Hall_Pot_Core", "Gaussian"), ("Hall_Pot_Core", "Chirp")),
}

_B_SOURCE_HOLDOUT = {
    "Corrosion": (("Hall_Air_Core", "Square", "z1"), ("Hall_Pot_Core", "Gaussian", "z2")),
    "Rivet_v1": (("Hall_Air_Core", "Gaussian", "z2"), ("Hall_Pot_Core", "Square", "z1")),
    "Rivet_v2": (("Hall_Pot_Core", "Square", "z2"), ("Hall_Air_Core", "Gaussian", "z1")),
}


def _fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _scan_map(inventory: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    scans = inventory.get("scans")
    if not isinstance(scans, Sequence) or isinstance(scans, (str, bytes)):
        raise ValueError("PECT inventory requires a scans sequence.")
    result: Dict[str, Mapping[str, Any]] = {}
    cells = set()
    for scan in scans:
        scan_id = str(scan.get("scan_id", ""))
        metadata = scan.get("metadata")
        if not scan_id or not isinstance(metadata, Mapping):
            raise ValueError("Every PECT scan needs scan_id and metadata.")
        if scan_id in result:
            raise ValueError(f"Duplicate PECT scan_id: {scan_id}")
        unknown = {axis: metadata.get(axis) for axis in ("sensor", "waveform", "liftoff")
                   if metadata.get(axis) not in AXES[axis]}
        if unknown or metadata.get("specimen") not in SPECIMENS:
            raise ValueError(f"Unknown or missing factorial metadata for {scan_id}: {unknown}")
        cell = tuple(metadata[key] for key in ("sensor", "specimen", "waveform", "liftoff"))
        if cell in cells:
            raise ValueError(f"Duplicate factorial cell {cell}")
        cells.add(cell)
        result[scan_id] = scan
    expected = set(itertools.product(AXES["sensor"], SPECIMENS, AXES["waveform"], AXES["liftoff"]))
    if cells != expected:
        raise ValueError(f"PECT inventory must contain the exact 81-cell factorial; missing={len(expected-cells)}, extra={len(cells-expected)}")
    return result


def _row_fingerprint(ids: Iterable[str], by_id: Mapping[str, Mapping[str, Any]]) -> str:
    return _fingerprint([
        (scan_id, str(by_id[scan_id].get("sha256", "")))
        for scan_id in sorted(ids)
    ])


def _arm_record(
    *, study_id: str, arm_id: str, source_group_id: str,
    source_fit: Sequence[str], source_selection: Sequence[str],
    source_calibration: Sequence[str], target_adapt: Sequence[str],
    target_query: Sequence[str], target_eval: Sequence[str],
    out_of_arm: Sequence[str], by_id: Mapping[str, Mapping[str, Any]],
    query_empty_reason: str | None = None,
) -> Dict[str, Any]:
    role_lists = {
        "source_fit_files": sorted(source_fit),
        "source_selection_files": sorted(source_selection),
        "source_calibration_files": sorted(source_calibration),
        "target_adapt_files": sorted(target_adapt),
        "target_query_files": sorted(target_query),
        "target_eval_files": sorted(target_eval),
        "out_of_arm_files": sorted(out_of_arm),
    }
    source_roles = role_lists["source_fit_files"] + role_lists["source_selection_files"] + role_lists["source_calibration_files"]
    if len(source_roles) != len(set(source_roles)):
        raise ValueError(f"Source role overlap in {arm_id}.")
    if set(source_roles) & set(role_lists["target_eval_files"]):
        raise ValueError(f"Source and target overlap in {arm_id}.")
    if set(role_lists["target_adapt_files"]) & set(role_lists["target_query_files"]):
        raise ValueError(f"Target adapt/query overlap in {arm_id}.")
    if set(role_lists["target_adapt_files"]) | set(role_lists["target_query_files"]) != set(role_lists["target_eval_files"]):
        raise ValueError(f"Target adapt/query do not partition T-eval in {arm_id}.")
    role_fingerprint = _fingerprint({key: value for key, value in role_lists.items()})
    source_role_fingerprint = _fingerprint({
        "source_group_id": source_group_id,
        "source_fit_files": role_lists["source_fit_files"],
        "source_selection_files": role_lists["source_selection_files"],
        "source_calibration_files": role_lists["source_calibration_files"],
        "source_raw_sha_fingerprint": _row_fingerprint(source_roles, by_id),
    })
    return {
        "study_id": study_id,
        "arm_id": arm_id,
        "source_group_id": source_group_id,
        **role_lists,
        "target_query_empty_reason": query_empty_reason,
        "role_fingerprint": role_fingerprint,
        "source_role_fingerprint": source_role_fingerprint,
        "raw_and_transform_fingerprints": {
            "source": _row_fingerprint(source_roles, by_id),
            "target": _row_fingerprint(role_lists["target_eval_files"], by_id),
        },
        "counts": {key.removesuffix("_files"): len(value) for key, value in role_lists.items()},
    }


def _axis_roles(axis: str, source_value: str, by_id: Mapping[str, Mapping[str, Any]]) -> Tuple[List[str], List[str], List[str]]:
    nuisance = NUISANCE_AXES[axis]
    source = [
        scan_id for scan_id, scan in by_id.items()
        if scan["metadata"][axis] == source_value
    ]
    if len(source) != 27:
        raise ValueError(f"A source group {axis}={source_value} must contain 27 files; found {len(source)}.")
    fit: List[str] = []
    selection: List[str] = []
    calibration: List[str] = []
    for specimen in SPECIMENS:
        select_block, calibration_block = _HOLDOUT_BLOCKS[(axis, specimen)]
        specimen_ids = [sid for sid in source if by_id[sid]["metadata"]["specimen"] == specimen]
        if len(specimen_ids) != 9:
            raise ValueError(f"A source group must have nine files for {specimen}.")
        for scan_id in specimen_ids:
            meta = by_id[scan_id]["metadata"]
            coordinate = tuple(meta[key] for key in nuisance)
            if coordinate == select_block:
                selection.append(scan_id)
            elif coordinate == calibration_block:
                calibration.append(scan_id)
            else:
                fit.append(scan_id)
    if (len(fit), len(selection), len(calibration)) != (21, 3, 3):
        raise AssertionError(f"A roles must be 21/3/3, got {(len(fit), len(selection), len(calibration))}.")
    return sorted(fit), sorted(selection), sorted(calibration)


def _build_axis_study(by_id: Mapping[str, Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    arms: List[Dict[str, Any]] = []
    groups: Dict[str, Dict[str, Any]] = {}
    for axis, levels in AXES.items():
        nuisance = NUISANCE_AXES[axis]
        for source_value in levels:
            source_group_id = f"axis:{axis}:{source_value}"
            fit, selection, calibration = _axis_roles(axis, source_value, by_id)
            groups[source_group_id] = {
                "source_group_id": source_group_id,
                "study_id": "AXIS",
                "source_fit_files": fit,
                "source_selection_files": selection,
                "source_calibration_files": calibration,
                "source_role_fingerprint": _fingerprint({
                    "source_group_id": source_group_id,
                    "fit": fit, "selection": selection, "calibration": calibration,
                    "raw_sha": _row_fingerprint(fit + selection + calibration, by_id),
                }),
            }
            for target_value in levels:
                if target_value == source_value:
                    continue
                arm_id = f"{axis}:{source_value}->{target_value}"
                target = [sid for sid, scan in by_id.items() if scan["metadata"][axis] == target_value]
                source_fit_nuisance = {
                    tuple(by_id[sid]["metadata"][key] for key in nuisance) +
                    (by_id[sid]["metadata"]["specimen"],)
                    for sid in fit
                }
                adapt, query = [], []
                for sid in target:
                    meta = by_id[sid]["metadata"]
                    key = tuple(meta[name] for name in nuisance) + (meta["specimen"],)
                    (adapt if key in source_fit_nuisance else query).append(sid)
                outside = [sid for sid, scan in by_id.items() if scan["metadata"][axis] not in {source_value, target_value}]
                if (len(target), len(adapt), len(query), len(outside)) != (27, 21, 6, 27):
                    raise AssertionError(f"A coverage mismatch for {arm_id}.")
                arms.append(_arm_record(
                    study_id="AXIS", arm_id=arm_id, source_group_id=source_group_id,
                    source_fit=fit, source_selection=selection, source_calibration=calibration,
                    target_adapt=adapt, target_query=query, target_eval=target,
                    out_of_arm=outside, by_id=by_id,
                ))
    return arms, list(groups.values())


def _build_compound_study(by_id: Mapping[str, Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    source = [
        sid for sid, scan in by_id.items()
        if scan["metadata"]["sensor"] in AXES["sensor"][:2]
        and scan["metadata"]["waveform"] in AXES["waveform"][:2]
        and scan["metadata"]["liftoff"] in AXES["liftoff"][:2]
    ]
    if len(source) != 24:
        raise ValueError(f"B source cube must contain 24 files; found {len(source)}.")
    fit: List[str] = []
    selection: List[str] = []
    calibration: List[str] = []
    for sid in source:
        meta = by_id[sid]["metadata"]
        selected_corner, calibration_corner = _B_SOURCE_HOLDOUT[meta["specimen"]]
        corner = (meta["sensor"], meta["waveform"], meta["liftoff"])
        if corner == selected_corner:
            selection.append(sid)
        elif corner == calibration_corner:
            calibration.append(sid)
        else:
            fit.append(sid)
    if (len(fit), len(selection), len(calibration)) != (18, 3, 3):
        raise AssertionError(f"B source roles must be 18/3/3, got {(len(fit), len(selection), len(calibration))}.")
    source_group_id = "compound:source_cube_air_pot_square_gaussian_z1_z2"
    source_group = {
        "source_group_id": source_group_id,
        "study_id": "COMPOUND",
        "source_fit_files": sorted(fit),
        "source_selection_files": sorted(selection),
        "source_calibration_files": sorted(calibration),
        "source_role_fingerprint": _fingerprint({
            "source_group_id": source_group_id,
            "fit": sorted(fit), "selection": sorted(selection), "calibration": sorted(calibration),
            "raw_sha": _row_fingerprint(fit + selection + calibration, by_id),
        }),
    }

    predicates = {
        "S": lambda m: m["sensor"] == "TMR" and m["waveform"] in ("Square", "Gaussian") and m["liftoff"] in ("z1", "z2"),
        "W": lambda m: m["sensor"] in ("Hall_Air_Core", "Hall_Pot_Core") and m["waveform"] == "Chirp" and m["liftoff"] in ("z1", "z2"),
        "L": lambda m: m["sensor"] in ("Hall_Air_Core", "Hall_Pot_Core") and m["waveform"] in ("Square", "Gaussian") and m["liftoff"] == "z3",
        "SW": lambda m: m["sensor"] == "TMR" and m["waveform"] == "Chirp" and m["liftoff"] in ("z1", "z2"),
        "SL": lambda m: m["sensor"] == "TMR" and m["waveform"] in ("Square", "Gaussian") and m["liftoff"] == "z3",
        "WL": lambda m: m["sensor"] in ("Hall_Air_Core", "Hall_Pot_Core") and m["waveform"] == "Chirp" and m["liftoff"] == "z3",
        "SWL": lambda m: m["sensor"] == "TMR" and m["waveform"] == "Chirp" and m["liftoff"] == "z3",
    }
    expected_counts = {"S": 12, "W": 12, "L": 12, "SW": 6, "SL": 6, "WL": 6, "SWL": 3}
    compound_arms: List[Dict[str, Any]] = []
    membership: List[str] = []
    for group_name, predicate in predicates.items():
        target = [sid for sid, scan in by_id.items() if sid not in source and predicate(scan["metadata"])]
        if len(target) != expected_counts[group_name]:
            raise AssertionError(f"B target group {group_name} must contain {expected_counts[group_name]}, found {len(target)}.")
        membership.extend(target)
        compound_arms.append(_arm_record(
            study_id="COMPOUND", arm_id=f"compound:{group_name}", source_group_id=source_group_id,
            source_fit=fit, source_selection=selection, source_calibration=calibration,
            target_adapt=target, target_query=[], target_eval=target,
            out_of_arm=[sid for sid in by_id if sid not in source and sid not in target],
            by_id=by_id, query_empty_reason="B is transductive-only; no target-query partition by protocol.",
        ))
    if len(membership) != 57 or len(set(membership)) != 57:
        raise AssertionError("B target groups must partition 57 unique acquisitions without overlap.")
    if set(source) & set(membership) or set(source) | set(membership) != set(by_id):
        raise AssertionError("B source and target groups must partition the 81 acquisitions.")
    return compound_arms, [source_group]


def build_roles(inventory: Mapping[str, Any], studies: Sequence[str] | None = None) -> Dict[str, Any]:
    """Build role and source-group records from the exact 81-file factorial inventory."""
    requested = list(studies or ("axis_all_ordered_pairs", "compound_novelty_groups"))
    allowed = {"axis_all_ordered_pairs", "compound_novelty_groups"}
    if not requested or len(requested) != len(set(requested)) or set(requested) - allowed:
        raise ValueError(f"Unsupported or duplicate PECT studies: {requested}")
    by_id = _scan_map(inventory)
    all_arms: List[Dict[str, Any]] = []
    all_groups: List[Dict[str, Any]] = []
    if "axis_all_ordered_pairs" in requested:
        arms, groups = _build_axis_study(by_id)
        all_arms.extend(arms)
        all_groups.extend(groups)
    if "compound_novelty_groups" in requested:
        arms, groups = _build_compound_study(by_id)
        all_arms.extend(arms)
        all_groups.extend(groups)

    axis_arms = [arm for arm in all_arms if arm["study_id"] == "AXIS"]
    compound_arms = [arm for arm in all_arms if arm["study_id"] == "COMPOUND"]
    axis_target_ids = [sid for arm in axis_arms for sid in arm["target_eval_files"]]
    axis_adapt_ids = [sid for arm in axis_arms for sid in arm["target_adapt_files"]]
    axis_query_ids = [sid for arm in axis_arms for sid in arm["target_query_files"]]
    compound_target_ids = [sid for arm in compound_arms for sid in arm["target_eval_files"]]
    coverage = {
        "axis_target_memberships": len(axis_target_ids),
        "axis_target_unique_ids": len(set(axis_target_ids)),
        "axis_adapt_memberships": len(axis_adapt_ids),
        "axis_adapt_unique_ids": len(set(axis_adapt_ids)),
        "axis_query_memberships": len(axis_query_ids),
        "axis_query_unique_ids": len(set(axis_query_ids)),
        "compound_target_memberships": len(compound_target_ids),
        "compound_target_unique_ids": len(set(compound_target_ids)),
        "combined_target_memberships": len(axis_target_ids) + len(compound_target_ids),
        "combined_unique_target_ids": len(set(axis_target_ids) | set(compound_target_ids)),
        "acquisitions_are_not_memberships": True,
    }
    if "axis_all_ordered_pairs" in requested:
        expected = (486, 81, 378, 81, 108, 45)
        actual = (coverage["axis_target_memberships"], coverage["axis_target_unique_ids"],
                 coverage["axis_adapt_memberships"], coverage["axis_adapt_unique_ids"],
                 coverage["axis_query_memberships"], coverage["axis_query_unique_ids"])
        if actual != expected or len(axis_arms) != 18:
            raise AssertionError(f"A18 coverage contract mismatch: arms={len(axis_arms)}, coverage={actual}.")
    if "compound_novelty_groups" in requested:
        expected = (57, 57)
        actual = (coverage["compound_target_memberships"], coverage["compound_target_unique_ids"])
        if actual != expected or len(compound_arms) != 7:
            raise AssertionError(f"B7 coverage contract mismatch: arms={len(compound_arms)}, coverage={actual}.")
    if set(requested) == allowed and coverage["combined_target_memberships"] != 543:
        raise AssertionError("Combined A+B target membership count must be 543.")

    result = {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "studies": requested,
        "inventory_fingerprint": inventory.get("inventory_fingerprint", _fingerprint(sorted(by_id))),
        "raw_content_hashes_verified": bool(inventory.get("raw_content_hashes_verified", False)),
        "arms": all_arms,
        "source_groups": all_groups,
        "coverage": coverage,
        "label_access_contract": {
            "role_construction": "metadata_only_no_annotation_resolver",
            "source_fit": "source_labels_allowed",
            "source_selection": "source_selection_only_diagnostic",
            "source_calibration": "features_only_labels_forbidden_until_scorer",
            "target_adapt": "unlabelled_features_only",
            "target_query": "excluded_from_training_and_query_features_until_model_lock",
            "target_eval": "prediction_after_model_lock_then_scorer_only",
        },
    }
    result["role_fingerprint"] = _fingerprint(result)
    return result

