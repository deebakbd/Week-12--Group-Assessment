# Credit-Card Assessment Preparation Summary

## Review Status

- Source records: 284,807
- Fraud records: 492 (0.1727%)
- Normal records: 284,315
- Missing values: 0
- Duplicate rows: 1,081
- Test rows: 56,962
- Test fraud cases: 98

## Best Classifier by PR-AUC

- Model: Extra Trees
- PR-AUC: 0.8744
- ROC-AUC: 0.9574
- Precision: 0.9518
- Recall: 0.8061
- F1: 0.8729

## Key Review Files

- [Broad dataset analysis](./creditcard_broad_analysis.md)
- [Classifier evaluation](./creditcard_classifier_evaluation.md)
- [Baseline comparative analysis](./creditcard_comparative_analysis.md)
- [Recall and confusion-matrix review](./creditcard_recall_and_confusion_matrices.md)
- [Classifier metrics](../tables/creditcard_classifier_results.csv)
- [Baseline comparison table](../tables/creditcard_baseline_comparison.csv)
- [Confusion-matrix details](../tables/creditcard_classifier_details.json)
- [Dataset profile](../tables/creditcard_column_profile.csv)
- [ROC figure](../figures/creditcard_classifier_roc.png)
- [Baseline metric comparison](../figures/creditcard_baseline_metrics.png)
- [Baseline error trade-off](../figures/creditcard_baseline_error_tradeoff.png)
- [Baseline PR-AUC delta](../figures/creditcard_baseline_pr_auc_delta.png)
- [Recall comparison](../figures/creditcard_recall_comparison.png)
- [Extra Trees confusion matrix](../figures/creditcard_confusion_matrix_extra_trees.png)
- [Random Forest confusion matrix](../figures/creditcard_confusion_matrix_random_forest.png)
- [Logistic Regression confusion matrix](../figures/creditcard_confusion_matrix_logistic_regression.png)
- [Hist Gradient Boosting confusion matrix](../figures/creditcard_confusion_matrix_hist_gradient_boosting.png)
- [Linear Discriminant Analysis confusion matrix](../figures/creditcard_confusion_matrix_linear_discriminant_analysis.png)
- [Dataset profile figure](../figures/creditcard_profile.png)
- [Processed data](../data/processed/creditcard.csv)

## Assessment Preparation Notes

- Use PR-AUC, recall, precision, F1, and false-negative cost rather than accuracy alone.
- The 0.5 classification threshold is not final for deployment.
- Review duplicate handling and threshold selection before implementation.
- The candidate model should be validated on a separate out-of-time test set when available.
