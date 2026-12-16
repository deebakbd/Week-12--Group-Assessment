from pathlib import Path

import pandas as pd


def generate_report(
    summary: pd.DataFrame,
    table_path: Path,
    figure_path: Path,
    report_path: Path,
) -> Path:
    """Generate a concise Markdown assessment report."""
    top = summary.head(5)
    bottom = summary.tail(5).sort_values("overall_progress")

    top_rows = "\n".join(
        f"| {int(row.group_id)} | {row.overall_progress:.3f} | "
        f"{row.completion_rate:.3f} | {row.on_time_rate:.3f} |"
        for row in top.itertuples()
    )
    attention_rows = "\n".join(
        f"| {int(row.group_id)} | {row.overall_progress:.3f} | "
        f"{row.completion_rate:.3f} | {row.on_time_rate:.3f} |"
        for row in bottom.itertuples()
    )

    report = f"""# Group Progress Assessment Report

## Executive Summary

The assessment compares completion, timeliness, peer review, and participation
scores across {summary['group_id'].nunique()} groups.

## Overall Progress by Group

![Group progress]({figure_path.as_posix()})

## Highest-Progress Groups

| Group | Overall | Completion | On-time |
|---:|---:|---:|---:|
{top_rows}

## Groups Requiring Review

| Group | Overall | Completion | On-time |
|---:|---:|---:|---:|
{attention_rows}

## Outputs

- Summary table: [`{table_path.as_posix()}`]({table_path.as_posix()})
- Figure: [`{figure_path.as_posix()}`]({figure_path.as_posix()})

## Integrity and Decision Checks

- Validate source records before making decisions.
- Investigate low completion and on-time rates separately.
- Use peer and participation scores only with transparent review criteria.
- Treat the current values as a reporting baseline, not as an individual judgment.
"""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report_path
