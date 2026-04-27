"""Rule-derived report statuses and rankings."""

from __future__ import annotations

import math
from typing import Any

REQUIRED_P_VALUE_KEYS = (
    "coverage_p_value",
    "independence_p_value",
    "tail_loss_p_value",
)
STATUS_ORDER = {"Pass": 0, "Watch": 1, "Fail": 2, "Missing": 3}
FAIL_P_VALUE_THRESHOLD = 0.05
WATCH_P_VALUE_THRESHOLD = 0.10
MIN_TRANSITION_OBSERVATIONS = 3
MIN_EXCEEDANCES_FOR_TAIL_TEST = 2


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _unavailable_diagnostic_reason(key: str, diagnostics: dict[str, Any]) -> str | None:
    observations = _optional_int(diagnostics.get("n_backtest"))
    exceedances = _optional_int(diagnostics.get("n_exceedances"))
    non_exceedances = (
        observations - exceedances
        if observations is not None and exceedances is not None
        else None
    )

    if key == "independence_p_value":
        if observations is not None and observations < MIN_TRANSITION_OBSERVATIONS:
            return "Independence test not applicable: fewer than 3 backtest windows"
        if exceedances is not None and exceedances < MIN_EXCEEDANCES_FOR_TAIL_TEST:
            return "Independence test not applicable: fewer than 2 VaR exceedances"
        if non_exceedances is not None and non_exceedances < MIN_EXCEEDANCES_FOR_TAIL_TEST:
            return "Independence test not applicable: fewer than 2 non-exceedances"
    if key == "tail_loss_p_value" and (
        exceedances is not None and exceedances < MIN_EXCEEDANCES_FOR_TAIL_TEST
    ):
        return "Tail-loss test not applicable: fewer than 2 VaR exceedances"
    return None


def _coverage_rejects_on_conservative_side(diagnostics: dict[str, Any]) -> bool:
    violation_rate = _optional_float(diagnostics.get("violation_rate"))
    expected_violation_rate = _optional_float(diagnostics.get("expected_violation_rate"))
    return (
        violation_rate is not None
        and expected_violation_rate is not None
        and violation_rate < expected_violation_rate
    )


def _is_missing_p_value(value: object) -> bool:
    if value is None:
        return True
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def _collect_p_value_reasons(p_values: dict[str, float]) -> list[str]:
    reasons = []
    for key, value in p_values.items():
        if key == "coverage_p_value":
            if value < WATCH_P_VALUE_THRESHOLD:
                reasons.append(f"{key} between 5% and 10%")
        elif value < FAIL_P_VALUE_THRESHOLD:
            reasons.append(f"{key} rejects at 5% (violation clustering or CVaR bias)")
        elif value < WATCH_P_VALUE_THRESHOLD:
            reasons.append(f"{key} between 5% and 10%")
    return reasons


def derive_status(
    diagnostics: dict[str, Any],
    *,
    tail_efficiency_watch: bool = False,
) -> dict[str, Any]:
    """Return Pass/Watch/Fail/Missing from p-values and tail-efficiency flag."""
    if diagnostics.get("missing_reason"):
        return {"status": "Missing", "reasons": [str(diagnostics["missing_reason"])]}

    missing = []
    unavailable = []
    p_values = {}
    for key in REQUIRED_P_VALUE_KEYS:
        value = diagnostics.get(key)
        if _is_missing_p_value(value):
            reason = _unavailable_diagnostic_reason(key, diagnostics)
            if reason is None:
                missing.append(key)
            else:
                unavailable.append(reason)
            continue
        p_values[key] = float(value)

    if missing:
        return {
            "status": "Missing",
            "reasons": [f"Missing required diagnostic: {key}" for key in missing],
        }

    # Only the coverage test (Kupiec) determines Fail — aligned with Basel traffic light.
    # Independence and tail-loss tests below threshold raise to Watch, not Fail.
    conservative_coverage_reject = (
        p_values.get("coverage_p_value", WATCH_P_VALUE_THRESHOLD) < FAIL_P_VALUE_THRESHOLD
        and _coverage_rejects_on_conservative_side(diagnostics)
    )
    coverage_p = p_values.get("coverage_p_value")
    if (
        coverage_p is not None
        and coverage_p < FAIL_P_VALUE_THRESHOLD
        and not conservative_coverage_reject
    ):
        return {
            "status": "Fail",
            "reasons": [
                "coverage_p_value rejects at 5%: violation rate inconsistent with model",
                *unavailable,
            ],
        }

    reasons = _collect_p_value_reasons(p_values)
    if conservative_coverage_reject:
        reasons.append("coverage_p_value rejects at 5% on conservative side")
    if tail_efficiency_watch:
        reasons.append("CVaR-VaR tail excess is materially above peers")
    if reasons:
        return {"status": "Watch", "reasons": reasons + unavailable}

    return {"status": "Pass", "reasons": ["Available diagnostics pass thresholds", *unavailable]}


def _min_p_value(diagnostics: dict[str, Any]) -> float | None:
    vals = [
        float(diagnostics[k])
        for k in REQUIRED_P_VALUE_KEYS
        if diagnostics.get(k) is not None and math.isfinite(float(diagnostics[k]))
    ]
    return min(vals) if vals else None


def ordered_leaderboard(models: list[dict[str, Any]], confidence_key: str) -> list[dict[str, Any]]:
    """Sort models by defensibility: status tier, then calibration gap, then min p-value."""
    rows = []
    for model in models:
        metric = model["metrics_by_confidence"][confidence_key]
        diag = metric.get("diagnostics", {})
        rows.append(
            {
                "model_id": model["model_id"],
                "family": model["family"],
                "method": model["method"],
                "status": metric["status"],
                "var": metric["var"],
                "cvar": metric["cvar"],
                "tail_excess_loss": metric["tail_excess_loss"],
                "rank": None,
                "violation_rate": diag.get("violation_rate"),
                "expected_violation_rate": diag.get("expected_violation_rate"),
                "calibration_gap": diag.get("calibration_gap"),
                "n_exceedances": diag.get("n_exceedances"),
                "n_backtest": diag.get("n_backtest"),
                "coverage_p_value": diag.get("coverage_p_value"),
                "independence_p_value": diag.get("independence_p_value"),
                "tail_loss_p_value": diag.get("tail_loss_p_value"),
                "mean_tail_residual": diag.get("mean_tail_residual"),
                "mean_quantile_loss": diag.get("mean_quantile_loss"),
            }
        )

    def _sort_key(row: dict[str, Any]) -> tuple:
        if row["status"] == "Missing":
            return (STATUS_ORDER["Missing"], float("inf"), float("inf"), float("inf"),
                    row["model_id"])
        cal_gap = row["calibration_gap"] if row["calibration_gap"] is not None else float("inf")
        min_p = _min_p_value(
            {k: row.get(k) for k in REQUIRED_P_VALUE_KEYS}
        )
        neg_min_p = -min_p if min_p is not None else float("inf")
        residual = row["mean_tail_residual"]
        pos_residual = max(0.0, residual) if residual is not None else 0.0
        return (STATUS_ORDER[row["status"]], cal_gap, neg_min_p, pos_residual, row["model_id"])

    rows.sort(key=_sort_key)
    for rank, row in enumerate((row for row in rows if row["status"] != "Missing"), start=1):
        row["rank"] = rank
    return rows
