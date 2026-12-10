"""Checkpoint Registry for PECT-JEPA Unified Pipeline V3.

Manages 7 pinned candidate checkpoints, enforces cryptographic SHA256 integrity
verification (fail-closed under V06), resolves run directories, and classifies
checkpoints into Restricted (Base Domain) vs Full (All-Condition) groups.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch

try:
    from ..pipeline.model_types import CheckpointIntegrityError
except (ImportError, ValueError):
    try:
        from src.pipeline.model_types import CheckpointIntegrityError
    except ImportError:
        class CheckpointIntegrityError(ValueError):
            """Raised when checkpoint hash or path verification fails."""
            pass


class CandidateGroup(str, Enum):
    """Architectural classification for legacy inference loaders."""
    RESTRICTED = "restricted"
    FULL = "full"


class CandidateRole(str, Enum):
    """Standardized roles in candidate selection and downstream transfer."""
    RESTRICTED_INCUMBENT = "restricted_incumbent"
    RESTRICTED_CHALLENGER_A = "restricted_challenger_a"
    RESTRICTED_CHALLENGER_B = "restricted_challenger_b"
    RESTRICTED_SIZING_CHALLENGER = "restricted_sizing_challenger"
    FULL_AP_CHALLENGER = "full_ap_challenger"
    FULL_INCUMBENT = "full_incumbent"
    FULL_NO_INV_CHALLENGER = "full_no_inv_challenger"


class CandidateScope(str, Enum):
    """Data scope of the pretraining run."""
    BASE16_CODE_INFERRED = "BASE16_CODE_INFERRED_NOT_TRAIN12_PROVEN"
    FULL_CODE_RECONSTRUCTED = "FULL_CODE_RECONSTRUCTED"
    FULL81_EXPLICIT = "FULL81_EXPLICIT"


@dataclass(frozen=True)
class CandidateMetadata:
    """Immutable metadata and cryptographic contract for a candidate checkpoint."""
    name: str
    run_dir: str
    checkpoint_relpath: str
    expected_sha256: str
    size_bytes: int
    epoch: int
    group: CandidateGroup
    role: CandidateRole
    scope: CandidateScope
    training_commit: str
    time_input_dim: int
    spec_cond_proj_present: bool
    zc_cond_head_present: bool
    legacy_loader_required: bool
    shared_feature_keys_count: int = 60
    description: str = ""

    def resolve_checkpoint_path(self, runs_root: Optional[Union[str, Path]] = None) -> Path:
        """Resolves absolute filesystem path to the checkpoint file with path-traversal protection."""
        if runs_root is None:
            # Default to standard project experiments location
            repo_root = Path(__file__).resolve().parents[2]
            runs_root = repo_root / "experiments" / "cross_condition" / "runs"
        base = Path(runs_root).resolve()
        target = (base / self.run_dir / self.checkpoint_relpath).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            raise CheckpointIntegrityError(
                f"Path traversal detected in candidate '{self.name}': {target} escapes base {base}"
            )
        return target

    def verify_integrity(self, runs_root: Optional[Union[str, Path]] = None) -> Path:
        """Verifies checkpoint file existence and SHA256 integrity (V06 fail-closed)."""
        ckpt_path = self.resolve_checkpoint_path(runs_root)
        if not ckpt_path.is_file():
            raise CheckpointIntegrityError(
                f"Checkpoint file not found (V06 fail-closed) for candidate '{self.name}': {ckpt_path}"
            )
        actual_sha = compute_sha256(ckpt_path)
        if actual_sha != self.expected_sha256:
            raise CheckpointIntegrityError(
                f"Checkpoint integrity violation for '{self.name}' (V06 fail-closed)!\n"
                f"Expected SHA256: {self.expected_sha256}\n"
                f"Actual SHA256:   {actual_sha}\n"
                f"File path:       {ckpt_path}"
            )
        return ckpt_path


def compute_sha256(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Computes SHA256 cryptographic digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


# Pinned specifications extracted directly from audited filesystem artifacts
PINNED_CANDIDATES: Dict[str, CandidateMetadata] = {
    "exp60_baseline_seed42": CandidateMetadata(
        name="exp60_baseline_seed42",
        run_dir="exp60_contpos_asyminv_fullctx_20261017_153225",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="217b2e9e7fc566534b68e08351592882b2c95a719dad3a42fe6e70963d798d3a",
        size_bytes=5334251,
        epoch=83,
        group=CandidateGroup.RESTRICTED,
        role=CandidateRole.RESTRICTED_INCUMBENT,
        scope=CandidateScope.BASE16_CODE_INFERRED,
        training_commit="360bedcfdec120733650702bb6da2715ab8c38fc",
        time_input_dim=131,
        spec_cond_proj_present=False,
        zc_cond_head_present=True,
        legacy_loader_required=True,
        description="Restricted incumbent, continuous position, asymmetric invariance, full context",
    ),
    "exp64a_direct_seed42": CandidateMetadata(
        name="exp64a_direct_seed42",
        run_dir="exp64a_diffusion_attention_20261019_082930",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="27c500340644bd803974985b044bdbf632ade4ba69b8f12503f7b4d4b2455807",
        size_bytes=5331371,
        epoch=58,
        group=CandidateGroup.RESTRICTED,
        role=CandidateRole.RESTRICTED_CHALLENGER_A,
        scope=CandidateScope.BASE16_CODE_INFERRED,
        training_commit="56649924d8c68624e3a435e4fbf68154607f8ee6",
        time_input_dim=133,
        spec_cond_proj_present=False,
        zc_cond_head_present=True,
        legacy_loader_required=True,
        description="Restricted challenger A, relative energy anchor, query projection modulation",
    ),
    "exp64b_direct_seed43": CandidateMetadata(
        name="exp64b_direct_seed43",
        run_dir="exp64b_twostream_backbone_20261019_083028",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="2c4861aed24fce57e9e4fa8562885209d7d59797fa4c99c29888d2132a71f6f2",
        size_bytes=5337899,
        epoch=100,
        group=CandidateGroup.RESTRICTED,
        role=CandidateRole.RESTRICTED_CHALLENGER_B,
        scope=CandidateScope.BASE16_CODE_INFERRED,
        training_commit="56649924d8c68624e3a435e4fbf68154607f8ee6",
        time_input_dim=133,
        spec_cond_proj_present=False,
        zc_cond_head_present=True,
        legacy_loader_required=True,
        description="Restricted challenger B, high source validation transfer candidate",
    ),
    "exp64c_direct_seed44": CandidateMetadata(
        name="exp64c_direct_seed44",
        run_dir="exp64c_grounded_condition_20261019_090029",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="bcbf7df2a0478030309f00ceba0abbb498f92a3fde171986273c6c0f50402d11",
        size_bytes=5431339,
        epoch=47,
        group=CandidateGroup.RESTRICTED,
        role=CandidateRole.RESTRICTED_SIZING_CHALLENGER,
        scope=CandidateScope.BASE16_CODE_INFERRED,
        training_commit="56649924d8c68624e3a435e4fbf68154607f8ee6",
        time_input_dim=133,
        spec_cond_proj_present=False,
        zc_cond_head_present=True,
        legacy_loader_required=True,
        description="Restricted sizing challenger, AdaLN condition modulation",
    ),
    "exp70_baseline_seed42": CandidateMetadata(
        name="exp70_baseline_seed42",
        run_dir="exp70_full_cross_pairing_20261023_175853",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="c7b897f6e1f4c49dd9c04c912294d8c928045f31c845f5a30d4bd74f5ecc3dc6",
        size_bytes=5676203,
        epoch=50,
        group=CandidateGroup.FULL,
        role=CandidateRole.FULL_AP_CHALLENGER,
        scope=CandidateScope.FULL_CODE_RECONSTRUCTED,
        training_commit="3a089a15f4f70ed4e862b7a73c61c2ad2fd6fab1",
        time_input_dim=133,
        spec_cond_proj_present=True,
        zc_cond_head_present=False,
        legacy_loader_required=False,
        description="Full AP challenger, full cross-pairing, spectral condition token c_B",
    ),
    "exp71a_direct_seed42": CandidateMetadata(
        name="exp71a_direct_seed42",
        run_dir="exp71a_with_linv_20261025_170051",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="10f3fd9bbd353c5e0e362efc5c6c25899a14f3f825c3301105d0c19ef1d5d959",
        size_bytes=5671787,
        epoch=37,
        group=CandidateGroup.FULL,
        role=CandidateRole.FULL_INCUMBENT,
        scope=CandidateScope.FULL81_EXPLICIT,
        training_commit="1f45a6c1d099f859bf533c3c6a2d00bc82c9e35a",
        time_input_dim=133,
        spec_cond_proj_present=True,
        zc_cond_head_present=False,
        legacy_loader_required=False,
        description="Full incumbent, with L_inv, best all-round downstream AUROC",
    ),
    "exp71b_direct_seed43": CandidateMetadata(
        name="exp71b_direct_seed43",
        run_dir="exp71b_no_linv_20261025_130038",
        checkpoint_relpath="checkpoints/best_cross_condition_jepa.pt",
        expected_sha256="6aa5146c27d758728c020948d5bcf0f850cd1ab3c33d606d8c7d2169e0c6bc86",
        size_bytes=5676779,
        epoch=76,
        group=CandidateGroup.FULL,
        role=CandidateRole.FULL_NO_INV_CHALLENGER,
        scope=CandidateScope.FULL81_EXPLICIT,
        training_commit="cd946b0fad11d0f7e0069c5944d959996b9faaed",
        time_input_dim=133,
        spec_cond_proj_present=True,
        zc_cond_head_present=False,
        legacy_loader_required=False,
        description="Full no-invariance challenger, pure cross-condition prediction",
    ),
}

# Short-name and run_dir aliases mapping to canonical candidate names
CANDIDATE_ALIASES: Dict[str, str] = {
    "exp60": "exp60_baseline_seed42",
    "exp60_contpos_asyminv_fullctx": "exp60_baseline_seed42",
    "exp60_contpos_asyminv_fullctx_20261017_153225": "exp60_baseline_seed42",
    "exp64a": "exp64a_direct_seed42",
    "exp64a_diffusion_attention": "exp64a_direct_seed42",
    "exp64a_diffusion_attention_20261019_082930": "exp64a_direct_seed42",
    "exp64b": "exp64b_direct_seed43",
    "exp64b_twostream_backbone": "exp64b_direct_seed43",
    "exp64b_twostream_backbone_20261019_083028": "exp64b_direct_seed43",
    "exp64c": "exp64c_direct_seed44",
    "exp64c_grounded_condition": "exp64c_direct_seed44",
    "exp64c_grounded_condition_20261019_090029": "exp64c_direct_seed44",
    "exp70": "exp70_baseline_seed42",
    "exp70_full_cross_pairing": "exp70_baseline_seed42",
    "exp70_full_cross_pairing_20261023_175853": "exp70_baseline_seed42",
    "exp71a": "exp71a_direct_seed42",
    "exp71a_with_linv": "exp71a_direct_seed42",
    "exp71a_with_linv_20261025_170051": "exp71a_direct_seed42",
    "exp71b": "exp71b_direct_seed43",
    "exp71b_no_linv": "exp71b_direct_seed43",
    "exp71b_no_linv_20261025_130038": "exp71b_direct_seed43",
}


def resolve_canonical_candidate_name(name_or_alias: str) -> str:
    """Resolves alias or canonical candidate name; raises CheckpointIntegrityError if unknown."""
    key = str(name_or_alias).strip()
    if key in PINNED_CANDIDATES:
        return key
    if key in CANDIDATE_ALIASES:
        return CANDIDATE_ALIASES[key]
    valid = sorted(list(PINNED_CANDIDATES.keys()))
    raise CheckpointIntegrityError(
        f"Unknown checkpoint candidate: '{name_or_alias}'. Valid candidates: {valid}"
    )


def get_candidate(name: str, runs_root: Optional[Union[str, Path]] = None, verify_hash: bool = True) -> CandidateMetadata:
    """Convenience function to retrieve and verify candidate metadata."""
    canonical_name = resolve_canonical_candidate_name(name)
    meta = PINNED_CANDIDATES[canonical_name]
    if verify_hash:
        meta.verify_integrity(runs_root)
    return meta


def resolve_checkpoint_path(
    candidate_or_name: Union[CandidateMetadata, str],
    runs_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolves absolute filesystem path to candidate checkpoint."""
    if isinstance(candidate_or_name, str):
        meta = PINNED_CANDIDATES[resolve_canonical_candidate_name(candidate_or_name)]
    else:
        meta = candidate_or_name
    return meta.resolve_checkpoint_path(runs_root)


def verify_candidate_integrity(
    candidate_or_name: Union[CandidateMetadata, str],
    runs_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Verifies existence, path security, and SHA256 integrity (V06 fail-closed)."""
    if isinstance(candidate_or_name, str):
        meta = PINNED_CANDIDATES[resolve_canonical_candidate_name(candidate_or_name)]
    else:
        meta = candidate_or_name
    return meta.verify_integrity(runs_root)


class CheckpointRegistry:
    """Authoritative registry for the 7 historical PECT-JEPA candidates."""

    _PINNED_CANDIDATES = PINNED_CANDIDATES
    _ALIASES = CANDIDATE_ALIASES

    def __init__(self, runs_root: Optional[Union[str, Path]] = None):
        self.runs_root = Path(runs_root) if runs_root else None

    @classmethod
    def list_candidates(cls) -> List[str]:
        """Returns sorted list of canonical candidate names."""
        return sorted(list(cls._PINNED_CANDIDATES.keys()))

    @classmethod
    def resolve_canonical_name(cls, name_or_alias: str) -> str:
        """Resolves alias or canonical candidate name."""
        return resolve_canonical_candidate_name(name_or_alias)

    def get_candidate(
        self,
        name: str,
        verify_hash: bool = True,
    ) -> CandidateMetadata:
        """Retrieves CandidateMetadata, resolves filesystem path, and verifies SHA256 integrity.

        Args:
            name: Candidate name or alias.
            verify_hash: If True, computes and verifies SHA256. Fails closed with
                         CheckpointIntegrityError if missing or mismatched (V06).

        Returns:
            CandidateMetadata instance.
        """
        canonical_name = self.resolve_canonical_name(name)
        meta = self._PINNED_CANDIDATES[canonical_name]
        if verify_hash:
            meta.verify_integrity(self.runs_root)
        return meta

    def resolve_path(self, name: str) -> Path:
        """Resolves absolute path for a candidate name or alias."""
        return resolve_checkpoint_path(name, self.runs_root)

    def load_checkpoint_data(
        self,
        name: str,
        map_location: str = "cpu",
        verify_hash: bool = True,
    ) -> Dict[str, Any]:
        """Verifies integrity and loads full checkpoint dict via torch.load."""
        meta = self.get_candidate(name, verify_hash=verify_hash)
        path = meta.resolve_checkpoint_path(self.runs_root)
        return torch.load(path, map_location=map_location, weights_only=False)


def audit_all_checkpoints(runs_root: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Audit every pinned candidate and return explicit per-file integrity evidence."""
    registry = CheckpointRegistry(runs_root)
    candidates: Dict[str, Dict[str, Any]] = {}
    failures: List[str] = []
    for name in registry.list_candidates():
        meta = registry._PINNED_CANDIDATES[name]
        try:
            path = meta.verify_integrity(registry.runs_root)
            actual_size = path.stat().st_size
            if actual_size != meta.size_bytes:
                raise CheckpointIntegrityError(
                    f"Checkpoint size mismatch for '{name}': expected {meta.size_bytes}, found {actual_size}."
                )
            candidates[name] = {
                "status": "PASS",
                "path": str(path),
                "sha256": meta.expected_sha256,
                "size_bytes": actual_size,
                "epoch": meta.epoch,
                "scope": meta.scope.value,
            }
        except Exception as exc:
            candidates[name] = {
                "status": "FAIL",
                "path": str(meta.resolve_checkpoint_path(registry.runs_root)),
                "expected_sha256": meta.expected_sha256,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(name)
    return {
        "status": "FAIL" if failures else "PASS",
        "candidate_count": len(candidates),
        "passed_count": len(candidates) - len(failures),
        "failed_candidates": failures,
        "candidates": candidates,
    }


__all__ = [
    "CandidateGroup",
    "CandidateRole",
    "CandidateScope",
    "CandidateMetadata",
    "CheckpointRegistry",
    "CheckpointIntegrityError",
    "PINNED_CANDIDATES",
    "CANDIDATE_ALIASES",
    "compute_sha256",
    "get_candidate",
    "resolve_canonical_candidate_name",
    "resolve_checkpoint_path",
    "verify_candidate_integrity",
    "audit_all_checkpoints",
]
