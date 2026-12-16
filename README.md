# Group Progress Assessment

A reproducible assessment workspace for dataset preparation, group-level analysis,
figures, summary tables, and report generation.

## Structure

- `data/raw/` - source datasets
- `data/processed/` - cleaned and transformed datasets
- `src/` - assessment implementation
- `figures/` - generated charts
- `tables/` - generated CSV tables
- `reports/` - generated reports
- `tests/` - validation tests

## Setup

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python -m src.main
```

The default run creates a reproducible synthetic dataset, processed data, summary
tables, a figure, and a Markdown assessment report.

When `data/raw/creditcard.xlsx` is present, the same run also evaluates five
classifiers for fraud detection (Logistic Regression, Random Forest, Extra Trees,
Hist Gradient Boosting, and Linear Discriminant Analysis). It writes classifier
metrics to `tables/creditcard_classifier_results.csv`, a ROC comparison to
`figures/creditcard_classifier_roc.png`, and a Markdown summary to
`reports/creditcard_classifier_evaluation.md`.
It also generates a baseline comparison against Logistic Regression, including
metric-delta and error-trade-off tables and charts in
`reports/creditcard_comparative_analysis.md`.
