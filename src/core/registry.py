"""Model registry and factory."""

from __future__ import annotations

from src.core.types import BaseRiskModel

type ModelFactory = type[BaseRiskModel]
_REGISTRY: dict[str, ModelFactory] = {}


def register_model(name: str, model_cls: ModelFactory) -> None:
    """Register a risk model class by CLI name."""
    if name in _REGISTRY and _REGISTRY[name] is not model_cls:
        message = f"Model already registered: {name}"
        raise ValueError(message)
    _REGISTRY[name] = model_cls


def get_model(name: str) -> BaseRiskModel:
    """Instantiate a registered model."""
    try:
        return _REGISTRY[name]()
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY))
        message = f"Unknown model {name!r}. Known models: {known}"
        raise KeyError(message) from exc


def list_models() -> tuple[str, ...]:
    """Return registered model names in stable order."""
    return tuple(sorted(_REGISTRY))
