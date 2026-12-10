"""
Manifest and Provenance Utilities for PECT-JEPA Protocol.

Provides authoritative hashing, manifest generation, cache key calculation,
model state identity hashing, and protocol role verification under the transductive probe transfer paradigm.
"""

import os
import sys
import json
import hashlib
import subprocess
from typing import Dict, List, Any, Optional, Set, Tuple

SCHEMA_VERSION = "2.0.0"


def compute_sha256(file_path: str, chunk_size: int = 65536) -> str:
    """Computes deterministic SHA256 checksum of a file."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_model_state_identity(model_or_state_dict: Any) -> str:
    """
    Computes deterministic SHA256 identity over all parameter and buffer bytes
    with strictly ordered keys, shapes, dtypes, and CPU contiguous bytes.
    Guarantees:
      - [1, 2] and [2, 1] produce different hashes (addresses Codex counterexample)
      - CPU copy and GPU copy of identical weights produce identical hashes
      - Detects any weight or buffer mutation
    """
    if hasattr(model_or_state_dict, "state_dict"):
        sd = model_or_state_dict.state_dict()
    elif isinstance(model_or_state_dict, dict):
        sd = model_or_state_dict
    else:
        raise TypeError(f"Expected torch.nn.Module or state_dict, got {type(model_or_state_dict)}")

    hasher = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        if not hasattr(v, "detach"):
            continue
        t_cpu = v.detach().cpu().contiguous()
        # Header with name, shape, dtype
        header = f"{k}:{tuple(t_cpu.shape)}:{str(t_cpu.dtype)}:".encode("utf-8")
        hasher.update(header)
        # Raw bytes
        hasher.update(t_cpu.numpy().tobytes())
    return hasher.hexdigest()


def get_git_info(repo_dir: Optional[str] = None) -> Dict[str, Any]:
    """Retrieves current git commit, branch, and dirty status."""
    cwd = repo_dir or os.getcwd()
    env = os.environ.copy()
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "NUL" if sys.platform == "win32" else "/dev/null"
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, env=env, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        commit = "unknown"

    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, env=env, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        branch = "unknown"

    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, env=env, stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = len(status_out) > 0
        dirty_files = [line.strip() for line in status_out.splitlines()] if dirty else []
    except Exception:
        dirty = True
        dirty_files = ["unknown"]

    return {
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
        "dirty_files": dirty_files[:50],  # cap length
    }


def canonical_file_identity(file_path: str, root_dir: Optional[str] = None) -> str:
    """
    Returns an authoritative, canonical file identity string relative to root_dir.
    Handles relative, absolute, Windows drive case, slash direction, and path equivalence.
    On Windows, comparisons are case-insensitive, so the returned canonical key is lowercase.
    """
    if not file_path:
        return ""
    if root_dir is None:
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    import pathlib
    root_path = pathlib.Path(root_dir).resolve()
    p = pathlib.Path(file_path)
    if not p.is_absolute():
        p = root_path / p

    try:
        p_res = p.resolve()
        rel = p_res.relative_to(root_path).as_posix()
    except Exception:
        rel = p.as_posix()

    if sys.platform == "win32":
        rel = rel.lower()
    return rel


def normalize_rel_path(path: str, root_dir: str) -> str:
    """Returns a forward-slash normalized path relative to root_dir."""
    abs_p = os.path.abspath(path)
    abs_r = os.path.abspath(root_dir)
    try:
        rel = os.path.relpath(abs_p, abs_r)
    except ValueError:
        rel = abs_p
    return rel.replace("\\", "/")


def build_cache_key(
    checkpoint_sha256: str,
    file_sha256: str,
    preprocessing_cfg: Dict[str, Any],
    topology_cfg: Dict[str, Any],
    calibration_cfg: Dict[str, Any],
    feature_definition: str,
    transform_csv_sha256: Optional[str] = None,
    file_transform: Optional[Dict[str, Any]] = None,
    code_version: Optional[str] = None,
) -> str:
    """
    Computes a strict SHA256 cache key.
    Any alteration to checkpoint / model identity, raw file, preprocessing, topology,
    calibration, feature definition, transform CSV, per-file registration, or code version
    produces a cache miss.
    """
    key_dict: Dict[str, Any] = {
        "checkpoint_sha256": checkpoint_sha256,
        "file_sha256": file_sha256,
        "preprocessing_cfg": preprocessing_cfg,
        "topology_cfg": topology_cfg,
        "calibration_cfg": calibration_cfg,
        "feature_definition": feature_definition,
    }
    if transform_csv_sha256 is not None:
        key_dict["transform_csv_sha256"] = transform_csv_sha256
    if file_transform is not None:
        key_dict["file_transform"] = {
            "rotation_deg": int(file_transform.get("rotation_deg", 0)),
            "flip_lr": int(file_transform.get("flip_lr", 0)),
            "flip_ud": int(file_transform.get("flip_ud", 0)),
            "crop_top": int(file_transform.get("crop_top", 15)),
            "crop_bottom": int(file_transform.get("crop_bottom", 15)),
            "crop_left": int(file_transform.get("crop_left", 15)),
            "crop_right": int(file_transform.get("crop_right", 15)),
        }
    if code_version is not None:
        key_dict["code_version"] = str(code_version)

    dumped = json.dumps(key_dict, sort_keys=True)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def build_protocol_manifest(
    root_dir: str,
    split_mode: str,
    seed: int,
    readout_fit_scope: str,
    encoder_pretrain_files: List[str],
    readout_fit_files: List[str],
    selection_files: List[str],
    target_unlabeled_files: List[str],
    checkpoint_path: Optional[str] = None,
    cli_args: Optional[Dict[str, Any]] = None,
    compute_checksums: bool = True,
    transform_csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constructs an authoritative protocol manifest verifying all role invariants.

    Roles:
    - encoder_pretrain_files: files seen during SSL pretraining (transductive overlap permitted).
    - readout_fit_files: files used to fit supervised probes (Train-only or Base-refit).
    - selection_files: validation files for model selection / hyperparameter tuning.
    - target_unlabeled_files: test files for final downstream transfer evaluation.

    Invariants:
    1. If readout_fit_scope == 'train':
       readout_fit_files MUST be strictly disjoint from selection_files and target_unlabeled_files.
    2. If readout_fit_scope == 'base_refit':
       readout_fit_files MUST be strictly disjoint from target_unlabeled_files (no test labels).
    """
    if readout_fit_scope not in ("train", "base_refit"):
        raise ValueError(f"Unknown readout_fit_scope: '{readout_fit_scope}'. Must be 'train' or 'base_refit'.")

    rel_fit = [normalize_rel_path(f, root_dir) for f in readout_fit_files]
    rel_val = [normalize_rel_path(f, root_dir) for f in selection_files]
    rel_test = [normalize_rel_path(f, root_dir) for f in target_unlabeled_files]
    rel_pre = [normalize_rel_path(f, root_dir) for f in encoder_pretrain_files]

    set_fit = set(rel_fit)
    set_val = set(rel_val)
    set_test = set(rel_test)

    # Invariant checks
    if readout_fit_scope == "train":
        overlap_val = set_fit.intersection(set_val)
        if overlap_val:
            raise ValueError(f"Protocol violation: fit pool overlaps with val pool in 'train' scope: {overlap_val}")
        overlap_test = set_fit.intersection(set_test)
        if overlap_test:
            raise ValueError(f"Protocol violation: fit pool overlaps with test pool in 'train' scope: {overlap_test}")
    elif readout_fit_scope == "base_refit":
        overlap_test = set_fit.intersection(set_test)
        if overlap_test:
            raise ValueError(f"Protocol violation: base_refit pool overlaps with test pool: {overlap_test}")

    # File inventory with optional SHA256 checksums
    all_referenced_files = sorted(list(set(rel_pre + rel_fit + rel_val + rel_test)))
    file_checksums: Dict[str, str] = {}
    if compute_checksums:
        for rf in all_referenced_files:
            abs_p = os.path.join(root_dir, rf)
            if os.path.isfile(abs_p):
                file_checksums[rf] = compute_sha256(abs_p)
            else:
                file_checksums[rf] = "missing"

    ckpt_sha256 = None
    if checkpoint_path and os.path.isfile(checkpoint_path):
        ckpt_sha256 = compute_sha256(checkpoint_path)

    csv_sha = None
    if transform_csv_path and os.path.isfile(transform_csv_path):
        csv_sha = compute_sha256(transform_csv_path)

    git_info = get_git_info(root_dir)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_name": "transductive_probe_transfer",
        "description": "Transductive paired cross-condition representation learning and probe transfer",
        "pairing_priors": "same specimen/coordinates and geometric registration used as prior",
        "split_mode": split_mode,
        "seed": seed,
        "readout_fit_scope": readout_fit_scope,
        "final_refit": bool(readout_fit_scope == "base_refit"),
        "provenance": {
            "checkpoint_path": normalize_rel_path(checkpoint_path, root_dir) if checkpoint_path else None,
            "checkpoint_sha256": ckpt_sha256,
            "transform_csv_path": normalize_rel_path(transform_csv_path, root_dir) if transform_csv_path else None,
            "transform_csv_sha256": csv_sha,
            "git_commit": git_info["commit"],
            "git_branch": git_info["branch"],
            "git_dirty": git_info["dirty"],
            "git_dirty_files": git_info["dirty_files"],
            "python_version": sys.version,
            "cli_args": cli_args or {},
        },
        "roles": {
            "encoder_pretrain_files": {
                "count": len(rel_pre),
                "transductive_overlap": len(set(rel_pre).intersection(set_test)) > 0,
                "files": rel_pre,
            },
            "readout_fit_files": {
                "count": len(rel_fit),
                "scope": readout_fit_scope,
                "files": rel_fit,
            },
            "selection_files": {
                "count": len(rel_val),
                "files": rel_val,
            },
            "target_unlabeled_files": {
                "count": len(rel_test),
                "files": rel_test,
            },
        },
        "file_checksums": file_checksums,
    }
    return manifest
