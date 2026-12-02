# Kestrel Warranty Fraud Detection

## Project Overview
A machine learning project designed to identify potentially fraudulent warranty claims and prioritize them for investigation.

## Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Matplotlib and Seaborn

## Project Structure

```text
Kestrel_Warranty_Fraud_Detection/
│
├── src/
│   ├── data_analysis.py
│   ├── data_quality.py
│   ├── duplicate_analysis.py
│   ├── prepare_data.py
│   ├── label_analysis.py
│   ├── policy_analysis.py
│   ├── feature_analysis.py
│   ├── train_model.py
│   ├── model_comparison.py
│   ├── partner_analysis.py
│   ├── final_model.py
│   ├── test_predictions.py
│   ├── check_submission.py
│   └── business_impact.py
│
├── models/
├── outputs/
├── data/
├── requirements.txt
├── FINAL_REPORT.md
└── README.md
```

## Methodology
1. Data quality assessment
2. Duplicate claim investigation
3. Exploratory data analysis
4. Feature engineering
5. Logistic Regression model training
6. Time-based validation
7. Fraud-risk score generation

## Validation Results

- PR-AUC: 0.0337
- ROC-AUC: 0.5812
- Validation records: 1,431
- Fraud cases identified in top 40 per month: 1 across May and June 2026

The current model has weak predictive performance and requires further improvement before production deployment.

## Output
The model generates fraud-risk scores for 2,252 unlabelled claims.

Output file: predictions.csv (repository root)

## Confidentiality
The original dataset and all customer or operational information are confidential and must not be uploaded to a public repository.