from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def analyze_creditcard(
    workbook_path: Path,
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    """Profile the credit-card workbook and compare fraud and normal transactions."""
    data = pd.read_excel(workbook_path, sheet_name="in")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_profile = pd.DataFrame({
        "column": data.columns,
        "dtype": data.dtypes.astype(str).values,
        "missing_count": data.isna().sum().values,
        "missing_pct": data.isna().mean().mul(100).round(4).values,
        "unique_count": data.nunique(dropna=True).values,
    })
    profile_path = tables_dir / "creditcard_column_profile.csv"
    data_profile.to_csv(profile_path, index=False)

    class_summary = pd.DataFrame({
        "row_count": data.groupby("Class").size(),
    }).reset_index()
    class_summary["percentage"] = (
        class_summary["row_count"].div(len(data)).mul(100).round(4)
    )

    if "Amount" in data.columns:
        amount_summary = (
            data.groupby("Class")["Amount"]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .reset_index()
            .round(4)
        )
    else:
        amount_summary = pd.DataFrame(columns=["Class"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    class_summary.plot(
        kind="bar",
        x="Class",
        y="row_count",
        ax=axes[0],
        legend=False,
        color=["steelblue", "crimson"],
    )
    axes[0].set_title("Transaction Count by Class")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Records")

    if "Amount" in data.columns:
        data["Amount"].clip(upper=data["Amount"].quantile(0.99)).plot(
            kind="hist",
            bins=50,
            ax=axes[1],
            color="darkorange",
            alpha=0.75,
        )
        axes[1].set_title("Amount Distribution (99th Percentile Clipped)")
        axes[1].set_xlabel("Amount")

    fig.tight_layout()
    figure_path = figures_dir / "creditcard_profile.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    processed_path = Path(tables_dir).parent / "data" / "processed" / "creditcard.csv"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(processed_path, index=False)
    return data_profile, amount_summary, profile_path, figure_path


def analyze_groups(
    data: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, Path]:
    """Generate group summaries, a table, and a progress figure."""
    summary = (
        data.groupby("group_id")
        .agg(
            completion_rate=("completion_rate", "mean"),
            on_time_rate=("on_time_rate", "mean"),
            peer_review_score=("peer_review_score", "mean"),
            participation_score=("participation_score", "mean"),
            member_records=("group_id", "size"),
        )
        .reset_index()
    )
    summary["overall_progress"] = (
        0.40 * summary["completion_rate"]
        + 0.30 * summary["on_time_rate"]
        + 0.15 * summary["peer_review_score"].div(10)
        + 0.15 * summary["participation_score"].div(10)
    )
    summary = summary.sort_values("overall_progress", ascending=False)

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    table_path = tables_dir / "group_progress_summary.csv"
    summary.to_csv(table_path, index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        summary["group_id"].astype(str),
        summary["overall_progress"],
        color="steelblue",
    )
    ax.set_xlabel("Group")
    ax.set_ylabel("Overall progress score")
    ax.set_title("Group Progress Assessment")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    figure_path = figures_dir / "group_progress.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    return summary, table_path
