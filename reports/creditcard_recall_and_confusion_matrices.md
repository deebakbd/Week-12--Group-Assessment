# Recall and Confusion-Matrix Review

## Dataset Disparity

- Normal transactions: 284,315
- Fraud transactions: 492
- Fraud share: 0.1727%
- Test fraud cases: 98

Recall measures the proportion of actual fraud cases detected:

`Recall = True Positives / (True Positives + False Negatives)`

## Recall Results

| Model | Recall | Frauds Detected (TP) | Frauds Missed (FN) | Actual Frauds | Normal Transactions Correctly Kept (TN) | Normal Transactions Flagged (FP) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9184 | 90 | 8 | 98 | 55,478 | 1,386 |
| Hist Gradient Boosting | 0.8980 | 88 | 10 | 98 | 56,653 | 211 |
| Extra Trees | 0.8061 | 79 | 19 | 98 | 56,860 | 4 |
| Linear Discriminant Analysis | 0.8061 | 79 | 19 | 98 | 56,847 | 17 |
| Random Forest | 0.7449 | 73 | 25 | 98 | 56,861 | 3 |

## Recall Visualisation

![Recall comparison](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/figures/creditcard_recall_comparison.png)

## Confusion Matrices

- **Logistic Regression:** [Confusion matrix](../figures/creditcard_confusion_matrix_logistic_regression.png)
- **Random Forest:** [Confusion matrix](../figures/creditcard_confusion_matrix_random_forest.png)
- **Extra Trees:** [Confusion matrix](../figures/creditcard_confusion_matrix_extra_trees.png)
- **Hist Gradient Boosting:** [Confusion matrix](../figures/creditcard_confusion_matrix_hist_gradient_boosting.png)
- **Linear Discriminant Analysis:** [Confusion matrix](../figures/creditcard_confusion_matrix_linear_discriminant_analysis.png)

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
