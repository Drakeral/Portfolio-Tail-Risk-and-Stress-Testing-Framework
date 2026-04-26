"""Shared constants for the CVaR framework."""

from collections.abc import Iterator, Mapping

from src.core.registry import get_model_spec, list_models


class _ModelOutputs(Mapping[str, tuple[str, str]]):
    """Dynamic compatibility view of model output metadata."""

    def __getitem__(self, model_name: str) -> tuple[str, str]:
        spec = get_model_spec(model_name)
        return spec.family, spec.method

    def __iter__(self) -> Iterator[str]:
        return iter(list_models())

    def __len__(self) -> int:
        return len(list_models())


MODEL_OUTPUTS: Mapping[str, tuple[str, str]] = _ModelOutputs()

QUARTER_END_DAY = {
    1: (3, 31),
    2: (6, 30),
    3: (9, 30),
    4: (12, 31),
}
