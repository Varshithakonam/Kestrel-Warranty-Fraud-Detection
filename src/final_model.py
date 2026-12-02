import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

train = pd.read_csv("data/train_cleaned.csv")
partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

data = train.merge(partners, on="partner_id", how="left")
data = data.merge(products, on="sku", how="left")

data["submitted_at"] = pd.to_datetime(data["submitted_at"])
data["submission_month"] = data["submitted_at"].dt.month

# Time-based split
training = data[data["submitted_at"] < "2026-05-01"].copy()
validation = data[data["submitted_at"] >= "2026-05-01"].copy()

# Calculate historical partner risk using training data only
partner_stats = training.groupby("partner_id")["is_fraud"].agg(
    partner_claim_count="count",
    partner_fraud_count="sum"
)

partner_stats["partner_fraud_rate"] = (
    partner_stats["partner_fraud_count"] + 1
) / (partner_stats["partner_claim_count"] + 50)

for df in [training, validation]:
    df["partner_fraud_rate"] = (
        df["partner_id"].map(partner_stats["partner_fraud_rate"])
        .fillna(training["is_fraud"].mean())
    )

numeric = [
    "days_since_purchase",
    "claim_amount_inr",
    "customer_prior_claims",
    "list_price_inr",
    "warranty_months",
    "submission_month",
    "partner_fraud_rate"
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

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),

    ("text", TfidfVectorizer(max_features=3000), text)
])

model = Pipeline([
    ("prep", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

X_train = training[numeric + categorical + [text]]
y_train = training["is_fraud"].astype(int)

X_val = validation[numeric + categorical + [text]]
y_val = validation["is_fraud"].astype(int)

print("Training final model...")
model.fit(X_train, y_train)

scores = model.predict_proba(X_val)[:, 1]

print("\nPR-AUC:", round(average_precision_score(y_val, scores), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, scores), 4))

validation["score"] = scores

for month, group in validation.groupby(
    validation["submitted_at"].dt.to_period("M")
):
    top40 = group.nlargest(40, "score")

    print(f"\n{month}")
    print("Fraud found in top 40:", int(top40["is_fraud"].sum()))

# Save model
joblib.dump(model, "models/final_model.pkl")

print("\nModel saved to models/final_model.pkl")