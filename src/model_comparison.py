import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

train = pd.read_csv("data/train_cleaned.csv")
partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

data = train.merge(partners, on="partner_id")
data = data.merge(products, on="sku")

data["submitted_at"] = pd.to_datetime(data["submitted_at"])
data["submission_month"] = data["submitted_at"].dt.month

training = data[data["submitted_at"] < "2026-05-01"]
validation = data[data["submitted_at"] >= "2026-05-01"]

numeric = [
    "days_since_purchase", "claim_amount_inr",
    "customer_prior_claims", "list_price_inr",
    "warranty_months", "submission_month"
]

categorical = [
    "partner_type", "city", "family",
    "sku", "photo_attached", "source"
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
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ))
])

X_train = training[numeric + categorical + [text]]
y_train = training["is_fraud"].astype(int)

X_val = validation[numeric + categorical + [text]]
y_val = validation["is_fraud"].astype(int)

print("Training Random Forest...")
model.fit(X_train, y_train)

scores = model.predict_proba(X_val)[:, 1]

print("\nPR-AUC:", round(average_precision_score(y_val, scores), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, scores), 4))

validation = validation.copy()
validation["score"] = scores

for month, group in validation.groupby(
    validation["submitted_at"].dt.to_period("M")
):
    top40 = group.nlargest(40, "score")
    print(
        f"\n{month}: Fraud found in top 40 = "
        f"{int(top40['is_fraud'].sum())}"
    )