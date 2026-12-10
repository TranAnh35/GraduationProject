"""Shared model types and source provenance used by the single pipeline."""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
import subprocess
from typing import Any, Dict, Union

class SchemaValidationError(ValueError):
    """Base exception for schema validation and fail-closed violations."""
    pass








def resolve_git_commit(project_root: Union[str, Path]) -> str:
    """Resolve HEAD for the repository containing project_root, or fail closed."""
    root = Path(project_root).resolve()
    repo_root = next((path for path in (root, *root.parents) if (path / ".git").exists()), None)
    if repo_root is None:
        return "unknown"
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo_root.as_posix()}", "-C", str(root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    revision = result.stdout.strip()
    if result.returncode != 0 or len(revision) not in (40, 64) or any(ch not in "0123456789abcdefABCDEF" for ch in revision):
        detail = result.stderr.strip() or f"git exited with {result.returncode}"
        return "unknown"
    return revision.lower()



class FrozenViolationError(SchemaValidationError):
    """Raised when frozen model parameters/buffers or optimizer constraints are violated."""
    pass



class AlgorithmType(str, Enum):
    """Domain adaptation and supervised algorithm baselines."""
    A0_SOURCE_ONLY = "source_only"
    A1_ERM = "erm"
    A2_DEEP_CORAL = "deep_coral"
    A3_DANN = "dann"
    A4_CDAN_MULTILINEAR = "cdan_multilinear"

    @classmethod
    def from_str(cls, value: Union[str, "AlgorithmType"]) -> "AlgorithmType":
        if isinstance(value, cls):
            return value
        val = str(value).strip().lower()
        mapping = {
            "a0": cls.A0_SOURCE_ONLY,
            "source_only": cls.A0_SOURCE_ONLY,
            "a1": cls.A1_ERM,
            "erm": cls.A1_ERM,
            "a2": cls.A2_DEEP_CORAL,
            "deep_coral": cls.A2_DEEP_CORAL,
            "coral": cls.A2_DEEP_CORAL,
            "a3": cls.A3_DANN,
            "dann": cls.A3_DANN,
            "a4": cls.A4_CDAN_MULTILINEAR,
            "cdan": cls.A4_CDAN_MULTILINEAR,
            "cdan_multilinear": cls.A4_CDAN_MULTILINEAR,
        }
        if val in mapping:
            return mapping[val]
        raise SchemaValidationError(f"Unknown AlgorithmType: '{value}'. Valid: {list(mapping.keys())}")



def to_dict_safe(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, paths, and containers to serializable primitives."""
    if isinstance(obj, Enum):
        return obj.value
    elif isinstance(obj, Path):
        return str(obj.resolve()).replace("\\", "/")
    elif is_dataclass(obj):
        fields_dict = asdict(obj)
        return {k: to_dict_safe(v) for k, v in fields_dict.items()}
    elif isinstance(obj, dict):
        return {str(k): to_dict_safe(v) for k, v in obj.items()}
    elif isinstance(obj, set):
        converted = [to_dict_safe(item) for item in obj]
        try:
            return sorted(converted)
        except TypeError:
            return sorted(converted, key=lambda x: str(x))
    elif isinstance(obj, (list, tuple)):
        return [to_dict_safe(item) for item in obj]
    return obj



@dataclass
class LatentAdapterConfig:
    """Adapter g_psi architecture configuration for Latent UDA on frozen JEPA features."""
    input_dim: int = 128
    hidden_dim: int = 64
    output_dim: int = 128
    dropout: float = 0.1
    zero_init_last: bool = True
    architecture: str = "legacy"
    depth: int = 4

    def validate(self) -> None:
        if self.architecture not in {"legacy", "pect_resnet", "matched_mlp"} or self.depth < 1 or self.hidden_dim < 1:
            raise SchemaValidationError("Invalid latent residual architecture/depth/width.")
        if self.architecture == "matched_mlp" and (self.depth, self.hidden_dim, self.dropout) != (4, 512, 0.1):
            raise SchemaValidationError("matched_mlp requires the same depth=4, hidden_dim=512, dropout=0.1 as Direct.")
        if not self.zero_init_last:
            raise SchemaValidationError("LatentAdapterConfig.zero_init_last must be True to preserve frozen JEPA features at init.")
        if self.input_dim != 128 or self.output_dim != 128:
            raise SchemaValidationError(f"LatentAdapterConfig input_dim ({self.input_dim}) and output_dim ({self.output_dim}) must both be 128.")

    def to_dict(self) -> Dict[str, Any]:
        return to_dict_safe(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LatentAdapterConfig":
        allowed = {f.name for f in fields(cls)}
        extra = set(data.keys()) - allowed
        if extra:
            raise SchemaValidationError(f"Unknown keys in LatentAdapterConfig: {sorted(list(extra))}")
        obj = cls(**data)
        obj.validate()
        return obj

