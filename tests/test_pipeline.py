from pathlib import Path

import pandas as pd

from src.data import create_synthetic_progress_dataset
from src.model_evaluation import evaluate_creditcard_models, generate_baseline_comparison


def test_synthetic_dataset(tmp_path: Path) -> None:
    output = tmp_path / "progress.csv"
    data = create_synthetic_progress_dataset(output)

    assert output.exists()
    assert len(data) == 600
    assert {"completion_rate", "on_time_rate", "group_id"} <= set(data.columns)
    assert data["completion_rate"].between(0, 1).all()


def test_creditcard_model_evaluation(tmp_path: Path) -> None:
    data = pd.DataFrame({
        "feature_1": list(range(100)) + [0] * 20,
        "feature_2": [1] * 120,
        "Class": [0] * 100 + [1] * 20,
    })

    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    reports_dir = tmp_path / "reports"
    results, results_path, roc_path, report_path = evaluate_creditcard_models(
        data,
        tables_dir,
        figures_dir,
        reports_dir,
    )

    assert len(results) == 5
    assert results_path.exists()
    assert roc_path.exists()
    assert report_path.exists()

    comparison, comparison_path, metric_chart, tradeoff_chart, comparative_report = (
        generate_baseline_comparison(
            results,
            tables_dir,
            figures_dir,
            reports_dir,
        )
    )

    assert len(comparison) == 5
    assert comparison_path.exists()
    assert metric_chart.exists()
    assert tradeoff_chart.exists()
    assert comparative_report.exists()
    assert (figures_dir / "creditcard_recall_comparison.png").exists()
    assert (reports_dir / "creditcard_recall_and_confusion_matrices.md").exists()
    assert (figures_dir / "creditcard_confusion_matrix_extra_trees.png").exists()
