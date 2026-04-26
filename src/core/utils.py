"""Small utility functions for paths, metadata, and serialization."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def ensure_dir(path: Path) -> Path:
    """Create a directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_timestamp() -> str:
    """Return an ISO timestamp in UTC."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def package_versions() -> dict[str, str]:
    """Return package versions relevant to reproducibility."""
    packages = ("numpy", "polars", "matplotlib", "pyyaml")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return versions


def to_plain_object(value: object) -> object:
    """Convert dataclasses, paths, and NumPy values into JSON-safe objects."""
    if is_dataclass(value):
        result = to_plain_object(asdict(value))
    elif isinstance(value, dict):
        result = {str(key): to_plain_object(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        result = [to_plain_object(item) for item in value]
    elif isinstance(value, Path):
        result = value.as_posix()
    elif isinstance(value, np.ndarray):
        result = value.tolist()
    elif isinstance(value, np.generic):
        result = value.item()
    else:
        result = value
    return result


def write_json(path: Path, payload: dict[str, object]) -> None:
    """Write a JSON file with stable indentation."""
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(to_plain_object(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
