# Kestrel Warranty Fraud Detection – Final Report

## 1. Project Overview

Built a machine learning pipeline to identify potentially fraudulent warranty claims and prioritize them for manual investigation.

The solution uses historical warranty claims, partner information, product details, and claim descriptions.

## 2. Dataset Analysis

- Original training records: 12,029
- Records with known labels: 11,814
- Records after cleaning and deduplication: 11,146
- Genuine claims: 11,005
- Fraudulent claims: 141
- Fraud rate after cleaning: 1.27%
- Unlabelled records excluded: 215
- Unlabelled test claims: 2,252

## 3. Data Quality Findings

- Identified 681 repeated claim IDs.
- Repeated records generally differed in submission date, consistent with claim resubmissions.
- Identified missing inspection notes and other data-quality limitations.
- Removed records with undecided fraud labels from supervised training.
- Retained the latest submission for repeated claim IDs.

## 4. Business Findings

- Fraud rates were higher in the May–June 2026 period than in the earlier period.
- Fraud rates differed across partner types.
- Claims below ₹2,000 showed a notable increase in fraud rate after the May 2026 policy change.
- These are observed associations, not proof of causation.

## 5. Machine Learning Approach

Implemented a Logistic Regression classification pipeline.

Features included:
- Claim amount
- Days since purchase
- Customer previous claims
- Product price
- Warranty duration
- Partner type
- Partner city
- Product family
- Claim source
- Claim description using TF-IDF

Used a time-based validation split:
- Training: Before May 2026
- Validation: May–June 2026

## 6. Model Evaluation

Validation results:

- PR-AUC: 0.0337
- ROC-AUC: 0.5812
- Validation records: 1,431
- Fraudulent validation records: 36

The model showed weak ranking performance and requires further improvement before operational deployment.

## 7. Investigation Capacity Analysis

Evaluated the top 40 model-ranked claims per month.

| Month | Claims Reviewed | Fraud Found | Fraud Value |
|---|---:|---:|---:|
| May 2026 | 40 | 0 | ₹0 |
| June 2026 | 40 | 1 | ₹1,526 |
| Total | 80 | 1 | ₹1,526 |

The results indicate that the current model does not yet reliably prioritize fraudulent claims within the investigation capacity.

## 8. Test Predictions

Generated fraud-risk scores for 2,252 unlabelled claims.

Output file: `predictions.csv` (repository root)

Validated:
- Correct number of records
- Correct column names
- No missing values
- No duplicate claim IDs
- All scores between 0 and 1
- Claim IDs match the sample submission

## 9. Limitations

- The number of confirmed fraudulent claims is small.
- Historical labels may contain errors, particularly in legacy Zoho records.
- Repeated claim submissions complicate data preparation.
- Validation performance is weak.
- The validation period covers only two months.
- Estimated fraud value is not equivalent to realized financial savings.

## 10. Recommendations

1. Improve historical fraud-label quality.
2. Collect more confirmed fraud examples.
3. Investigate repeated claims and suspicious partner patterns.
4. Evaluate additional models and feature engineering approaches.
5. Monitor precision and recall at the 40-claim monthly investigation limit.
6. Conduct a controlled pilot before using model scores to influence payouts.

## 11. Conclusion

The project delivers a complete initial fraud-detection workflow, including data cleaning, exploratory analysis, model training, validation, and test prediction generation.

The analysis identifies potential business risk patterns, but the current model is not sufficiently reliable for production decisions. Further validation and improvement are necessary before deployment.