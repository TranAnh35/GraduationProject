"""Source paths and the single project-level campaign output location."""
from pathlib import Path


def code_root() -> Path:
    return Path(__file__).resolve().parents[1]


def repository_root() -> Path:
    return code_root().parents[0]


def experiments_root() -> Path:
    return repository_root() / "experiments" / "pect_pipeline"


def resolve_run_root(value: str | Path | None = None) -> Path:
    if value is None:
        path = experiments_root() / "main"
    else:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (repository_root() / path if path.parts[0].lower() == "experiments"
                    else experiments_root() / path)
    return validate_run_root(path)


def validate_run_root(value: str | Path) -> Path:
    path = Path(value).resolve()
    base = experiments_root().resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Campaign output must stay under {base}; received {path}")
    return path
