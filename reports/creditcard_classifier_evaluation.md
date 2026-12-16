# Credit-Card Classifier Evaluation

## Experimental Setup

- Source: `data/raw/creditcard.xlsx`
- Target: `Class` (`1` = fraud, `0` = normal)
- Split: 80% training / 20% test with stratification
- Random seed: 42
- Training rows: 227,845
- Test rows: 56,962
- Fraud cases in test set: 98

Five classifiers were evaluated using the fraud probability for ranking. Predictions
use the default 0.5 probability threshold. PR-AUC is emphasized because the data is
highly imbalanced.

## Classifier Results

| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Extra Trees | 0.9996 | 0.9030 | 0.9518 | 0.8061 | 0.8729 | 0.9574 | 0.8744 | 56,860 | 4 | 19 | 79 |
| Random Forest | 0.9995 | 0.8724 | 0.9605 | 0.7449 | 0.8391 | 0.9525 | 0.8557 | 56,861 | 3 | 25 | 73 |
| Hist Gradient Boosting | 0.9961 | 0.9471 | 0.2943 | 0.8980 | 0.4433 | 0.9511 | 0.7345 | 56,653 | 211 | 10 | 88 |
| Logistic Regression | 0.9755 | 0.9470 | 0.0610 | 0.9184 | 0.1144 | 0.9721 | 0.7190 | 55,478 | 1,386 | 8 | 90 |
| Linear Discriminant Analysis | 0.9994 | 0.9029 | 0.8229 | 0.8061 | 0.8144 | 0.9811 | 0.7083 | 56,847 | 17 | 19 | 79 |

## ROC Comparison

![ROC curves](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/figures/creditcard_classifier_roc.png)

## Interpretation

- `PR-AUC` summarizes precision/recall ranking and is more informative than accuracy here.
- `Recall` shows how many actual fraud cases are detected.
- `Precision` shows how many predicted fraud cases are actually fraudulent.
- False positives (`FP`) represent normal transactions incorrectly flagged.
- False negatives (`FN`) represent fraudulent transactions missed by the model.

## Results Files

- Metrics table: [`C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/tables/creditcard_classifier_results.csv`](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/tables/creditcard_classifier_results.csv)
- Test split details and confusion matrices are stored in this report.

## Deployment Note

The reported 0.5-threshold metrics are not automatically optimal. Choose a threshold
based on the organization's fraud-review capacity and fraud-loss costs.
