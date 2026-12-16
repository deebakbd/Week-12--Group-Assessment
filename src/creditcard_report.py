from pathlib import Path

import pandas as pd


def generate_creditcard_report(
    data: pd.DataFrame,
    column_profile: pd.DataFrame,
    amount_summary: pd.DataFrame,
    profile_path: Path,
    figure_path: Path,
    report_path: Path,
) -> Path:
    """Generate a broad Markdown report for the credit-card workbook."""
    row_count = len(data)
    duplicate_count = int(data.duplicated().sum())
    missing_count = int(data.isna().sum().sum())

    class_counts = data["Class"].value_counts().sort_index()
    normal_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_pct = fraud_count / row_count * 100 if row_count else 0

    amount_lines = ""
    if not amount_summary.empty:
        amount_lines = "\n".join(
            f"| {int(row['Class'])} | {row['count']:.0f} | "
            f"{row['mean']:.4f} | {row['median']:.4f} | "
            f"{row['std']:.4f} | {row['min']:.4f} | {row['max']:.4f} |"
            for _, row in amount_summary.iterrows()
        )

    missing_columns = column_profile[column_profile["missing_count"] > 0]
    missing_summary = (
        "\n".join(
            f"- `{row.column}`: {row.missing_count} ({row.missing_pct:.4f}%)"
            for row in missing_columns.itertuples()
        )
        if not missing_columns.empty
        else "- No missing values detected."
    )

    report = f"""# Credit Card Broad Analysis Report

## Dataset Overview

- Source: `data/raw/creditcard.xlsx`
- Sheet: `in`
- Records: {row_count:,}
- Columns: {len(data.columns):,}
- Duplicate rows: {duplicate_count:,}
- Total missing values: {missing_count:,}

## Class Balance

- Normal transactions (`Class = 0`): {normal_count:,}
- Fraud transactions (`Class = 1`): {fraud_count:,}
- Fraud share: {fraud_pct:.4f}% of records

## Missing Values

{missing_summary}

## Transaction Amount Comparison

| Class | Count | Mean | Median | Std Dev | Min | Max |
|---:|---:|---:|---:|---:|---:|---:|
{amount_lines or '| No Amount column available | - | - | - | - | - | - |'}

## Visual Profile

![Credit-card profile]({figure_path.as_posix()})

## Integrity and Decision Notes

- The dataset is highly imbalanced; accuracy alone is not a reliable assessment metric.
- Evaluate fraud detection using precision, recall, false-positive rate, and cost.
- Review duplicate and missing-row handling before modeling.
- Keep `Class` separate from training features when conducting protected or leakage audits.
- Scale/transform features and use out-of-time or stratified validation.

## Data Profile

- Full column profile: [`{profile_path.as_posix()}`]({profile_path.as_posix()})
- Duplicate rows and class imbalance should be documented before model deployment.
"""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report_path
