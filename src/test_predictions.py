import pandas as pd
import joblib

train = pd.read_csv("data/train_cleaned.csv")
test = pd.read_csv("data/test_unlabelled.csv")

partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

# Merge test data
test = test.merge(partners, on="partner_id", how="left")
test = test.merge(products, on="sku", how="left")

test["submitted_at"] = pd.to_datetime(test["submitted_at"])
test["submission_month"] = test["submitted_at"].dt.month

numeric = [
    "days_since_purchase",
    "claim_amount_inr",
    "customer_prior_claims",
    "list_price_inr",
    "warranty_months",
    "submission_month"
]

categorical = [
    "partner_type",
    "city",
    "family",
    "sku",
    "photo_attached",
    "source"
]

text = "claim_description"

features = numeric + categorical + [text]

# Train baseline model on all labelled cleaned data
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("text", TfidfVectorizer(max_features=3000, ngram_range=(1, 2)), text)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

X_train = train.merge(partners, on="partner_id").merge(products, on="sku")
X_train["submitted_at"] = pd.to_datetime(X_train["submitted_at"])
X_train["submission_month"] = X_train["submitted_at"].dt.month

model.fit(X_train[features], X_train["is_fraud"].astype(int))

# Predict test fraud scores
test["score"] = model.predict_proba(test[features])[:, 1]

submission = test[["claim_id", "score"]]

submission.to_csv("outputs/submission.csv", index=False)

print("Predictions generated:", len(submission))
print("Submission saved to outputs/submission.csv")
print(submission.head())