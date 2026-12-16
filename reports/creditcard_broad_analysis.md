# Credit Card Broad Analysis Report

## Dataset Overview

- Source: `data/raw/creditcard.xlsx`
- Sheet: `in`
- Records: 284,807
- Columns: 31
- Duplicate rows: 1,081
- Total missing values: 0

## Class Balance

- Normal transactions (`Class = 0`): 284,315
- Fraud transactions (`Class = 1`): 492
- Fraud share: 0.1727% of records

## Missing Values

- No missing values detected.

## Transaction Amount Comparison

| Class | Count | Mean | Median | Std Dev | Min | Max |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 284315 | 88.2910 | 22.0000 | 250.1051 | 0.0000 | 25691.1600 |
| 1 | 492 | 122.2113 | 9.2500 | 256.6833 | 0.0000 | 2125.8700 |

## Visual Profile

![Credit-card profile](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/figures/creditcard_profile.png)

## Integrity and Decision Notes

- The dataset is highly imbalanced; accuracy alone is not a reliable assessment metric.
- Evaluate fraud detection using precision, recall, false-positive rate, and cost.
- Review duplicate and missing-row handling before modeling.
- Keep `Class` separate from training features when conducting protected or leakage audits.
- Scale/transform features and use out-of-time or stratified validation.

## Data Profile

- Full column profile: [`C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/tables/creditcard_column_profile.csv`](C:/Users/mfch5.UNN/Documents/GroupProgressAssessment/tables/creditcard_column_profile.csv)
- Duplicate rows and class imbalance should be documented before model deployment.
