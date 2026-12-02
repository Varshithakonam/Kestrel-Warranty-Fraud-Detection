
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score
)

# Load datasets
train = pd.read_csv("data/train_cleaned.csv")
partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

# Merge partner and product information
data = train.merge(partners, on="partner_id", how="left")
data = data.merge(products, on="sku", how="left")

data["submitted_at"] = pd.to_datetime(data["submitted_at"])
data["submission_month"] = data["submitted_at"].dt.month

# Time-based training and validation split
training = data[data["submitted_at"] < "2026-05-01"].copy()
validation = data[data["submitted_at"] >= "2026-05-01"].copy()

print("\n========== MODEL TRAINING ==========")
print("Training records:", len(training))
print("Validation records:", len(validation))

# Features
numeric_features = [
    "days_since_purchase",
    "claim_amount_inr",
    "customer_prior_claims",
    "list_price_inr",
    "warranty_months",
    "submission_month"
]

categorical_features = [
    "partner_type",
    "city",
    "family",
    "sku",
    "photo_attached",
    "source"
]

text_feature = "claim_description"

# Numeric preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combined preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
        (
            "text",
            TfidfVectorizer(max_features=3000, ngram_range=(1, 2)),
            text_feature
        )
    ]
)

# Logistic Regression model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    )
])

# Prepare training and validation data
X_train = training[
    numeric_features + categorical_features + [text_feature]
]

y_train = training["is_fraud"].astype(int)

X_val = validation[
    numeric_features + categorical_features + [text_feature]
]

y_val = validation["is_fraud"].astype(int)

# Train
print("\nTraining model...")
model.fit(X_train, y_train)

# Predict fraud probabilities
predictions = model.predict_proba(X_val)[:, 1]

# Evaluation
print("\n========== MODEL EVALUATION ==========")

print(
    "PR-AUC:",
    round(average_precision_score(y_val, predictions), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_val, predictions), 4)
)

print("\nClassification report:")
predicted_labels = (predictions >= 0.5).astype(int)

print(
    classification_report(
        y_val,
        predicted_labels,
        zero_division=0
    )
)

# Top 40 investigation results per month
validation = validation.copy()
validation["fraud_score"] = predictions

print("\n========== TOP 40 BUSINESS IMPACT ==========")

total_fraud_found = 0
total_fraud_value = 0
total_claims_reviewed = 0

for month, group in validation.groupby(
    validation["submitted_at"].dt.to_period("M")
):

    top40 = group.nlargest(40, "fraud_score")

    fraud_claims = top40[top40["is_fraud"] == 1]

    fraud_count = len(fraud_claims)
    fraud_value = fraud_claims["claim_amount_inr"].sum()

    total_claims_reviewed += len(top40)
    total_fraud_found += fraud_count
    total_fraud_value += fraud_value

    print(f"\nMonth: {month}")
    print("Claims reviewed:", len(top40))
    print("Fraudulent claims found:", fraud_count)
    print("Precision at 40:", round(fraud_count / len(top40), 4))
    print("Fraud value captured: ₹", round(fraud_value, 2))

print("\n========== OVERALL VALIDATION SUMMARY ==========")
print("Total claims reviewed:", total_claims_reviewed)
print("Total fraudulent claims found:", total_fraud_found)
print("Total fraud value captured: ₹", round(total_fraud_value, 2))

print("\n========== COMPLETED ==========")