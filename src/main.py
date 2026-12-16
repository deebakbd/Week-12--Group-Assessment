from pathlib import Path

from .analysis import analyze_groups, analyze_creditcard
from .creditcard_report import generate_creditcard_report
from .data import create_synthetic_progress_dataset
from .model_evaluation import evaluate_creditcard_models, generate_baseline_comparison
from .report import generate_report


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    raw_path = ROOT / "data" / "raw" / "group_progress.csv"
    processed_path = ROOT / "data" / "processed" / "group_progress.csv"
    tables_dir = ROOT / "tables"
    figures_dir = ROOT / "figures"
    reports_dir = ROOT / "reports"

    data = create_synthetic_progress_dataset(raw_path)
    data.to_csv(processed_path, index=False)

    summary, table_path = analyze_groups(data, tables_dir, figures_dir)
    figure_path = figures_dir / "group_progress.png"
    report_path = generate_report(
        summary,
        table_path,
        figure_path,
        reports_dir / "group_progress_report.md",
    )

    print(f"Processed data: {processed_path}")
    print(f"Summary table: {table_path}")
    print(f"Figure: {figure_path}")
    print(f"Report: {report_path}")

    creditcard_path = ROOT / "data" / "raw" / "creditcard.xlsx"
    if creditcard_path.exists():
        column_profile, amount_summary, profile_path, creditcard_figure = (
            analyze_creditcard(
                creditcard_path,
                tables_dir,
                figures_dir,
            )
        )
        import pandas as pd
        creditcard_data = pd.read_excel(creditcard_path, sheet_name="in")
        creditcard_report = generate_creditcard_report(
            creditcard_data,
            column_profile,
            amount_summary,
            profile_path,
            creditcard_figure,
            reports_dir / "creditcard_broad_analysis.md",
        )
        evaluation_results, results_path, roc_path, evaluation_report = (
            evaluate_creditcard_models(
                creditcard_data,
                tables_dir,
                figures_dir,
                reports_dir,
            )
        )
        print(f"Credit-card profile: {profile_path}")
        print(f"Credit-card figure: {creditcard_figure}")
        print(f"Credit-card report: {creditcard_report}")
        print(f"Classifier results: {results_path}")
        print(f"Classifier ROC figure: {roc_path}")
        print(f"Classifier report: {evaluation_report}")
        baseline_comparison, comparison_path, metric_chart, tradeoff_chart, comparative_report = (
            generate_baseline_comparison(
                evaluation_results,
                tables_dir,
                figures_dir,
                reports_dir,
                baseline="Logistic Regression",
            )
        )
        print(f"Baseline comparison: {comparison_path}")
        print(f"Baseline metric figure: {metric_chart}")
        print(f"Baseline error figure: {tradeoff_chart}")
        print(f"Comparative report: {comparative_report}")


if __name__ == "__main__":
    main()
