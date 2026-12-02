import pandas as pd

train = pd.read_csv("data/train_cleaned.csv")
partners = pd.read_csv("data/partners.csv")
products = pd.read_csv("data/products.csv")

print("\n========== FEATURE ANALYSIS ==========")

# Merge partner information
data = train.merge(
    partners,
    on="partner_id",
    how="left"
)

# Merge product information
data = data.merge(
    products,
    on="sku",
    how="left"
)

print("\n1. Combined dataset shape:")
print(data.shape)

print("\n2. Missing values after merging:")
print(data.isnull().sum())

print("\n3. Partner types:")
print(data["partner_type"].value_counts())

print("\n4. Product families:")
print(data["family"].value_counts())

print("\n5. Fraud rate by partner type:")
print(
    data.groupby("partner_type")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n6. Fraud rate by product family:")
print(
    data.groupby("family")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n========== ANALYSIS COMPLETED ==========")