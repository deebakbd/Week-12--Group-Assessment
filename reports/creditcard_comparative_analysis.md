# Comparative Classifier Analysis

## Baseline

**Baseline model:** `Logistic Regression`

The baseline is a balanced Logistic Regression, so all metric and error deltas
below describe change relative to this interpretable reference. Delta values are
calculated as each model minus the baseline.

## Comparative Outcomes

| Model | Accuracy | Balanced Accuracy | Precision (Delta) | Recall (Delta) | F1 (Delta) | ROC-AUC (Delta) | PR-AUC (Delta) | FP (Delta) | FN (Delta) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Extra Trees | 0.9996 | 0.9030 | 0.9518 (delta +0.8908) | 0.8061 (delta -0.1122) | 0.8729 (delta +0.7586) | 0.9574 (delta -0.0147) | 0.8744 (delta +0.1555) | 4 (delta -1382) | 19 (delta +11) |
| Random Forest | 0.9995 | 0.8724 | 0.9605 (delta +0.8996) | 0.7449 (delta -0.1735) | 0.8391 (delta +0.7247) | 0.9525 (delta -0.0196) | 0.8557 (delta +0.1367) | 3 (delta -1383) | 25 (delta +17) |
| Hist Gradient Boosting | 0.9961 | 0.9471 | 0.2943 (delta +0.2333) | 0.8980 (delta -0.0204) | 0.4433 (delta +0.3290) | 0.9511 (delta -0.0210) | 0.7345 (delta +0.0155) | 211 (delta -1175) | 10 (delta +2) |
| Logistic Regression (baseline) | 0.9755 | 0.9470 | 0.0610 (delta +0.0000) | 0.9184 (delta +0.0000) | 0.1144 (delta +0.0000) | 0.9721 (delta +0.0000) | 0.7190 (delta +0.0000) | 1,386 (delta +0) | 8 (delta +0) |
| Linear Discriminant Analysis | 0.9994 | 0.9029 | 0.8229 (delta +0.7619) | 0.8061 (delta -0.1122) | 0.8144 (delta +0.7001) | 0.9811 (delta +0.0090) | 0.7083 (delta -0.0106) | 17 (delta -1369) | 19 (delta +11) |

## Visual Comparison

![Metric comparison](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/figures/creditcard_baseline_metrics.png)

![Baseline error trade-off](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/figures/creditcard_baseline_error_tradeoff.png)

![PR-AUC baseline delta](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/figures/creditcard_baseline_pr_auc_delta.png)

## Key Findings

- **Leading PR-AUC model:** `Extra Trees` at `0.8744`.
- Compared with the baseline, it changes PR-AUC by `+0.1555`.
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

- Comparison table: [`C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/tables/creditcard_baseline_comparison.csv`](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/tables/creditcard_baseline_comparison.csv)
- Baseline: `Logistic Regression`
- Baseline is applied only after all models use the same stratified holdout.
