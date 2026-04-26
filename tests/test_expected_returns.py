import numpy as np
import pytest

from src.core.expected_returns import convert_expected_returns_to_quarterly


def test_quarterly_expected_returns_are_copied_without_conversion():
    values = np.array([0.01, 0.02])

    converted = convert_expected_returns_to_quarterly(values, "quarterly")

    np.testing.assert_allclose(converted, values)
    assert converted is not values


@pytest.mark.parametrize(
    ("frequency", "expected"),
    [
        ("annual", (1.08**0.25) - 1.0),
        ("cumulative_3y", (1.08 ** (1.0 / 12.0)) - 1.0),
    ],
)
def test_expected_returns_are_converted_to_quarterly_means(frequency, expected):
    converted = convert_expected_returns_to_quarterly(np.array([0.08]), frequency)

    np.testing.assert_allclose(converted, np.array([expected]))


@pytest.mark.parametrize(
    ("values", "frequency", "match"),
    [
        (np.array([-1.0]), "annual", "greater than -100%"),
        (np.array([0.05]), "weekly", "Unsupported"),
    ],
)
def test_expected_return_conversion_rejects_invalid_inputs(values, frequency, match):
    with pytest.raises(ValueError, match=match):
        convert_expected_returns_to_quarterly(values, frequency)
