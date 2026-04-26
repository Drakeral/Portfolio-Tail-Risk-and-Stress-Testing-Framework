"""Model registry and factory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.types import BaseRiskModel

type ModelFactory = type[BaseRiskModel]


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Registry metadata for one risk model."""

    name: str
    family: str
    method: str
    model_cls: ModelFactory
    config_key: str | None = None

    def __post_init__(self) -> None:
        """Default config key to the CLI model name."""
        if self.config_key is None:
            object.__setattr__(self, "config_key", self.name)


_REGISTRY: dict[str, ModelSpec] = {}


def register_model_spec(spec: ModelSpec) -> None:
    """Register a risk model spec by CLI name."""
    if spec.name in _REGISTRY and _REGISTRY[spec.name] != spec:
        message = f"Model already registered: {spec.name}"
        raise ValueError(message)
    _REGISTRY[spec.name] = spec


def register_model(
    name: str,
    model_cls: ModelFactory,
    *,
    family: str,
    method: str,
    config_key: str | None = None,
) -> None:
    """Register a risk model class with output metadata."""
    register_model_spec(
        ModelSpec(
            name=name,
            family=family,
            method=method,
            model_cls=model_cls,
            config_key=config_key,
        )
    )


def get_model_spec(name: str) -> ModelSpec:
    """Return a registered model spec."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY))
        message = f"Unknown model {name!r}. Known models: {known}"
        raise KeyError(message) from exc


def get_model(name: str) -> BaseRiskModel:
    """Instantiate a registered model."""
    spec = get_model_spec(name)
    model = spec.model_cls()
    model.model_name = spec.name
    model.family = spec.family
    return model


def list_model_specs() -> tuple[ModelSpec, ...]:
    """Return registered model specs in stable order."""
    return tuple(_REGISTRY[name] for name in sorted(_REGISTRY))


def list_models() -> tuple[str, ...]:
    """Return registered model names in stable order."""
    return tuple(sorted(_REGISTRY))


def model_output_dir(results_dir: str | Path, model_name: str) -> Path:
    """Return output directory for a registered model under `results_dir`."""
    spec = get_model_spec(model_name)
    return Path(results_dir) / spec.family / spec.method
