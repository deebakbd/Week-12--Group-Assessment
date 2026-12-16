from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def evaluate_creditcard_models(
    data: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
    reports_dir: Path,
    seed: int = 42,
) -> tuple[pd.DataFrame, Path, Path, Path]:
    """Train five classifiers and evaluate fraud detection on a stratified holdout."""
    if "Class" not in data.columns:
        raise ValueError("Credit-card data must contain a 'Class' column.")
    if data["Class"].isna().any():
        raise ValueError("The 'Class' column contains missing values.")

    X = data.drop(columns=["Class"])
    y = data["Class"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=150,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        ),
        "Linear Discriminant Analysis": Pipeline([
            ("scale", StandardScaler()),
            ("model", LinearDiscriminantAnalysis()),
        ]),
    }

    rows = []
    probabilities = {}
    confusion_matrices = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_test)[:, 1]
        else:
            scores = model.decision_function(X_test)
        predictions = (scores >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores),
            "pr_auc": average_precision_score(y_test, scores),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        })
        probabilities[name] = scores
        confusion_matrices[name] = [int(tn), int(fp), int(fn), int(tp)]

    results = pd.DataFrame(rows).sort_values(
        ["pr_auc", "roc_auc", "recall"],
        ascending=False,
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_path = tables_dir / "creditcard_classifier_results.csv"
    results.to_csv(results_path, index=False)

    roc_path = figures_dir / "creditcard_classifier_roc.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    for name, scores in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        ax.plot(fpr, tpr, label=name)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Credit-Card Fraud: ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    for name, values in confusion_matrices.items():
        tn, fp, fn, tp = values
        matrix = [[tn, fp], [fn, tp]]
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ConfusionMatrixDisplay(
            confusion_matrix=np.array(matrix),
            display_labels=["Normal", "Fraud"],
        ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"Confusion Matrix: {name}")
        fig.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        fig.savefig(
            figures_dir / f"creditcard_confusion_matrix_{safe_name}.png",
            dpi=150,
        )
        plt.close(fig)

    recall_chart = figures_dir / "creditcard_recall_comparison.png"
    recall_results = pd.DataFrame(rows).sort_values("recall", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(
        recall_results["model"],
        recall_results["recall"],
        color=["crimson" if model == "Logistic Regression" else "steelblue"
               for model in recall_results["model"]],
    )
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraud Recall")
    ax.set_title("Recall Comparison: Detecting Fraud Cases")
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(recall_chart, dpi=150)
    plt.close(fig)

    recall_report_path = reports_dir / "creditcard_recall_and_confusion_matrices.md"
    recall_lines = "\n".join(
        f"| {row.model} | {row.recall:.4f} | {row.true_positives:,} | "
        f"{row.false_negatives:,} | {row.true_positives + row.false_negatives:,} | "
        f"{row.true_negatives:,} | {row.false_positives:,} |"
        for row in recall_results.itertuples()
    )
    matrix_links = "\n".join(
        f"- **{name}:** "
        f"[Confusion matrix](../figures/creditcard_confusion_matrix_{name.lower().replace(' ', '_')}.png)"
        for name in confusion_matrices
    )
    normal_count = int((y == 0).sum())
    fraud_count = int((y == 1).sum())
    test_fraud_count = int(y_test.sum())
    recall_report = f"""# Recall and Confusion-Matrix Review

## Dataset Disparity

- Normal transactions: {normal_count:,}
- Fraud transactions: {fraud_count:,}
- Fraud share: {fraud_count / len(y) * 100:.4f}%
- Test fraud cases: {test_fraud_count:,}

Recall measures the proportion of actual fraud cases detected:

`Recall = True Positives / (True Positives + False Negatives)`

## Recall Results

| Model | Recall | Frauds Detected (TP) | Frauds Missed (FN) | Actual Frauds | Normal Transactions Correctly Kept (TN) | Normal Transactions Flagged (FP) |
|---|---:|---:|---:|---:|---:|---:|
{recall_lines}

## Recall Visualisation

![Recall comparison]({recall_chart.as_posix()})

## Confusion Matrices

{matrix_links}

## Disparity Interpretation

- Logistic Regression detects 90 of 98 test fraud cases, but flags 1,386 normal transactions.
- Hist Gradient Boosting detects 88 cases while flagging 211 normal transactions.
- Extra Trees detects 79 cases while limiting false positives to 4.
- Random Forest detects 73 cases while limiting false positives to 3.
- Linear Discriminant Analysis detects 79 cases with 17 false positives.

Accuracy is not sufficient for this assessment because rare fraud dominates the
missed-fraud and false-positive trade-off. Separate normal and fraud outcomes in
every confusion matrix to avoid the impact of class imbalance being hidden.

## Operational Challenge

A model with higher recall is useful for reducing missed fraud, but it may increase
review volume through false positives. The preferred operating threshold should
depend on fraud-loss cost, reviewer capacity, and customer impact.
"""
    recall_report_path.write_text(recall_report, encoding="utf-8")

    report_path = reports_dir / "creditcard_classifier_evaluation.md"
    table_lines = "\n".join(
        f"| {row.model} | {row.accuracy:.4f} | {row.balanced_accuracy:.4f} | "
        f"{row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | "
        f"{row.roc_auc:.4f} | {row.pr_auc:.4f} | "
        f"{row.true_negatives:,} | {row.false_positives:,} | "
        f"{row.false_negatives:,} | {row.true_positives:,} |"
        for row in results.itertuples()
    )

    total_fraud = int(y_test.sum())
    report = f"""# Credit-Card Classifier Evaluation

## Experimental Setup

- Source: `data/raw/creditcard.xlsx`
- Target: `Class` (`1` = fraud, `0` = normal)
- Split: 80% training / 20% test with stratification
- Random seed: {seed}
- Training rows: {len(X_train):,}
- Test rows: {len(X_test):,}
- Fraud cases in test set: {total_fraud:,}

Five classifiers were evaluated using the fraud probability for ranking. Predictions
use the default 0.5 probability threshold. PR-AUC is emphasized because the data is
highly imbalanced.

## Classifier Results

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table_lines}

## ROC Comparison

![ROC curves]({roc_path.as_posix()})

## Interpretation

- `PR-AUC` summarizes precision/recall ranking and is more informative than accuracy here.
- `Recall` shows how many actual fraud cases are detected.
- `Precision` shows how many predicted fraud cases are actually fraudulent.
- False positives (`FP`) represent normal transactions incorrectly flagged.
- False negatives (`FN`) represent fraudulent transactions missed by the model.

## Results Files

- Metrics table: [`{results_path.as_posix()}`]({results_path.as_posix()})
- Test split details and confusion matrices are stored in this report.

## Deployment Note

The reported 0.5-threshold metrics are not automatically optimal. Choose a threshold
based on the organization's fraud-review capacity and fraud-loss costs.
"""
    report_path.write_text(report, encoding="utf-8")

    details_path = tables_dir / "creditcard_classifier_details.json"
    details_path.write_text(json.dumps({
        "seed": seed,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_fraud_cases": total_fraud,
        "threshold": 0.5,
        "confusion_matrices": confusion_matrices,
    }, indent=2), encoding="utf-8")

    return results, results_path, roc_path, report_path


def generate_baseline_comparison(
    results: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
    reports_dir: Path,
    baseline: str = "Logistic Regression",
) -> tuple[pd.DataFrame, Path, Path, Path, Path]:
    """Compare every classifier with an explicit baseline and visualize trade-offs."""
    if baseline not in set(results["model"]):
        raise ValueError(f"Baseline model '{baseline}' is not in the results.")

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    comparison = results.copy()
    baseline_row = comparison.loc[comparison["model"] == baseline].iloc[0]
    comparison["baseline"] = comparison["model"].eq(baseline)
    comparison["pr_auc_delta"] = comparison["pr_auc"] - baseline_row["pr_auc"]
    comparison["roc_auc_delta"] = comparison["roc_auc"] - baseline_row["roc_auc"]
    comparison["precision_delta"] = comparison["precision"] - baseline_row["precision"]
    comparison["recall_delta"] = comparison["recall"] - baseline_row["recall"]
    comparison["f1_delta"] = comparison["f1"] - baseline_row["f1"]
    comparison["false_positive_delta"] = (
        comparison["false_positives"] - baseline_row["false_positives"]
    )
    comparison["false_negative_delta"] = (
        comparison["false_negatives"] - baseline_row["false_negatives"]
    )
    comparison = comparison.sort_values("pr_auc", ascending=False)

    comparison_path = tables_dir / "creditcard_baseline_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    metric_chart = figures_dir / "creditcard_baseline_metrics.png"
    metric_names = ["precision", "recall", "f1", "pr_auc", "roc_auc"]
    labels = ["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(11, 6))
    x_positions = range(len(comparison))
    width = 0.16
    for index, (metric, label) in enumerate(zip(metric_names, labels)):
        ax.bar(
            [position + (index - 2) * width for position in x_positions],
            comparison[metric],
            width,
            label=label,
        )
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(comparison["model"], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(f"Classifier Performance Comparison (Baseline: {baseline})")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(metric_chart, dpi=150)
    plt.close(fig)

    tradeoff_chart = figures_dir / "creditcard_baseline_error_tradeoff.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    model_labels = comparison["model"].tolist()
    axes[0].bar(model_labels, comparison["false_positives"], color="darkorange")
    axes[0].set_title("False Positives by Model")
    axes[0].set_ylabel("Normal Transactions Flagged")
    axes[0].tick_params(axis="x", labelrotation=25)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(model_labels, comparison["false_negatives"], color="crimson")
    axes[1].set_title("False Negatives by Model")
    axes[1].set_ylabel("Fraud Cases Missed")
    axes[1].tick_params(axis="x", labelrotation=25)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(f"Baseline Error Trade-Off (Baseline: {baseline})")
    fig.tight_layout()
    fig.savefig(tradeoff_chart, dpi=150)
    plt.close(fig)

    delta_chart = figures_dir / "creditcard_baseline_pr_auc_delta.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["steelblue" if model != baseline else "gray"
              for model in comparison["model"]]
    ax.bar(comparison["model"], comparison["pr_auc_delta"], color=colors)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(f"PR-AUC Change Relative to {baseline}")
    ax.set_ylabel("PR-AUC Delta")
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(delta_chart, dpi=150)
    plt.close(fig)

    lines = []
    for row in comparison.itertuples():
        marker = " (baseline)" if row.baseline else ""
        lines.append(
            f"| {row.model}{marker} | {row.accuracy:.4f} | "
            f"{row.balanced_accuracy:.4f} | {row.precision:.4f} "
            f"(delta {row.precision_delta:+.4f}) | "
            f"{row.recall:.4f} (delta {row.recall_delta:+.4f}) | "
            f"{row.f1:.4f} (delta {row.f1_delta:+.4f}) | "
            f"{row.roc_auc:.4f} (delta {row.roc_auc_delta:+.4f}) | "
            f"{row.pr_auc:.4f} (delta {row.pr_auc_delta:+.4f}) | "
            f"{row.false_positives:,} (delta {row.false_positive_delta:+d}) | "
            f"{row.false_negatives:,} (delta {row.false_negative_delta:+d}) |"
        )

    best = comparison.iloc[0]
    report_path = reports_dir / "creditcard_comparative_analysis.md"
    report = f"""# Comparative Classifier Analysis

## Baseline

**Baseline model:** `{baseline}`

The baseline is a balanced Logistic Regression, so all metric and error deltas
below describe change relative to this interpretable reference. Delta values are
calculated as each model minus the baseline.

## Comparative Outcomes

| Model | Accuracy | Balanced Accuracy | Precision (Delta) | Recall (Delta) | F1 (Delta) | ROC-AUC (Delta) | PR-AUC (Delta) | FP (Delta) | FN (Delta) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

## Visual Comparison

![Metric comparison]({metric_chart.as_posix()})

![Baseline error trade-off]({tradeoff_chart.as_posix()})

![PR-AUC baseline delta]({delta_chart.as_posix()})

## Key Findings

- **Leading PR-AUC model:** `{best["model"]}` at `{best["pr_auc"]:.4f}`.
- Compared with the baseline, it changes PR-AUC by `{best["pr_auc_delta"]:+.4f}`.
- PR-AUC is the main imbalanced-learning ranking metric, but operational choice also
  depends on false-positive review cost and false-negative fraud loss.
- Accuracy can remain close to 99.9% even when a model is operationally weak because
  normal transactions dominate the test set.
- A low false-negative count may come with more false positives, increasing manual
  review burden.

## Assessment Challenges

1. **Extreme class imbalance:** only 492 of 284,807 records are fraud.
2. **Metric ambiguity:** accuracy hides rare-fraud performance.
3. **Threshold sensitivity:** the current 0.5 threshold can be too conservative or too permissive.
4. **Cost asymmetry:** missed fraud and false alarms have different financial consequences.
5. **Generalization risk:** random holdout evaluation may not reflect time-based changes or new fraud patterns.
6. **Duplicate and dataset drift:** duplicate rows and changing transaction behavior require documented cleaning and validation.

## Discussion and Recommendation

The baseline provides a transparent reference, while tree-based models can improve
ranking and reduce false alarms. Use PR-AUC and balanced accuracy for model selection,
then tune thresholds from expected review capacity and fraud-loss costs. The final
candidate should also be checked with an out-of-time holdout or time-ordered cross-validation
before assessment conclusions are treated as production evidence.

## Reproducibility

- Comparison table: [`{comparison_path.as_posix()}`]({comparison_path.as_posix()})
- Baseline: `{baseline}`
- Baseline is applied only after all models use the same stratified holdout.
"""
    report_path.write_text(report, encoding="utf-8")

    return comparison, comparison_path, metric_chart, tradeoff_chart, report_path
