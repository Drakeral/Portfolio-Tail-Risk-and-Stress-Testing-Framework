from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/bbg_data")
REPORT_DIR = DATA_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

issues = []
summary = []

def add_issue(file, severity, issue_type, date=None, column=None, message="", value=None):
    issues.append({
        "file": file,
        "severity": severity,
        "issue_type": issue_type,
        "date": date,
        "column": column,
        "message": message,
        "value": value,
    })

for path in sorted(DATA_DIR.glob("*.parquet")):
    name = path.stem
    df = pd.read_parquet(path)

    required = {"date", "adj_close"}
    missing = required - set(df.columns)

    if missing:
        for col in missing:
            add_issue(name, "ERROR", "missing_required_column", column=col,
                      message=f"Missing required column: {col}")
        continue

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")

    if df["date"].isna().any():
        add_issue(name, "ERROR", "invalid_date", column="date",
                  message="Invalid/null dates found.", value=int(df["date"].isna().sum()))

    if df["date"].duplicated().any():
        add_issue(name, "ERROR", "duplicate_dates", column="date",
                  message="Duplicate dates found.", value=int(df["date"].duplicated().sum()))

    df = df.sort_values("date")

    null_prices = int(df["adj_close"].isna().sum())
    if null_prices > 0:
        add_issue(name, "ERROR", "missing_adj_close", column="adj_close",
                  message="Missing adj_close values found.", value=null_prices)

    non_positive = int((df["adj_close"] <= 0).sum())
    if non_positive > 0:
        add_issue(name, "ERROR", "non_positive_adj_close", column="adj_close",
                  message="Zero/negative adj_close values found.", value=non_positive)

    returns = df["adj_close"].pct_change()
    outliers = returns[returns.abs() > 0.20].dropna()

    for idx, val in outliers.items():
        add_issue(name, "WARNING", "return_outlier", date=df.loc[idx, "date"],
                  column="adj_close", message="Return exceeds 20%.", value=float(val))

    file_issues = [x for x in issues if x["file"] == name]
    errors = sum(x["severity"] == "ERROR" for x in file_issues)
    warnings = sum(x["severity"] == "WARNING" for x in file_issues)

    summary.append({
        "file": name,
        "row_count": len(df),
        "min_date": df["date"].min(),
        "max_date": df["date"].max(),
        "columns": ", ".join(df.columns),
        "null_count_total": int(df.isna().sum().sum()),
        "error_count": errors,
        "warning_count": warnings,
        "usable_for_return_analysis": errors == 0,
        "usable_for_portfolio_construction": errors == 0,
        "final_verdict": "FAIL" if errors else ("PASS WITH WARNINGS" if warnings else "PASS"),
    })

summary_df = pd.DataFrame(summary)
issues_df = pd.DataFrame(issues)

summary_df.to_parquet(REPORT_DIR / "validation_summary.parquet", index=False)
issues_df.to_parquet(REPORT_DIR / "issues.parquet", index=False)

lines = [
    "# Bloomberg Data Validation Report",
    "",
    "## Overview",
    "- Purpose: validation of Bloomberg `date` and `adj_close` parquet datasets for CVaR analysis.",
    f"- Source folder: `{DATA_DIR}`",
    f"- Files validated: {len(summary_df)}",
    "",
    "## Dataset Summary",
]

for _, row in summary_df.iterrows():
    lines += [
        f"### {row['file']}",
        f"- Rows: {row['row_count']}",
        f"- Date range: {row['min_date']} to {row['max_date']}",
        f"- Columns: {row['columns']}",
        f"- Total null count: {row['null_count_total']}",
        f"- Errors: {row['error_count']}",
        f"- Warnings: {row['warning_count']}",
        f"- Verdict: {row['final_verdict']}",
        "",
    ]

lines.append("## Issues")
if issues_df.empty:
    lines.append("_No issues found._")
else:
    for _, row in issues_df.iterrows():
        lines.append(
            f"- `{row['severity']}` `{row['issue_type']}` in `{row['file']}`"
            f"{'' if pd.isna(row['date']) else f' on {row['date']}'}: "
            f"{row['message']} Value: {row['value']}"
        )

lines += [
    "",
    "## Overall Conclusion",
    f"- Verdict mix: {summary_df['final_verdict'].value_counts().to_dict()}",
]

(REPORT_DIR / "validation_report.md").write_text("\n".join(lines))

print("Validation complete.")
print(f"Report written to: {REPORT_DIR / 'validation_report.md'}")