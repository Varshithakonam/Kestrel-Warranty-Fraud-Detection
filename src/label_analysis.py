import pandas as pd

train = pd.read_csv("data/train_cleaned.csv")

train["submitted_at"] = pd.to_datetime(train["submitted_at"])

print("\n========== LABEL QUALITY ANALYSIS ==========")

print("\n1. Fraud distribution by source:")
print(
    train.groupby("source")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n2. Fraud distribution by year and month:")

train["month"] = train["submitted_at"].dt.to_period("M")

print(
    train.groupby("month")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n3. Fraud distribution before and after October 2025:")

train["period"] = train["submitted_at"].apply(
    lambda x: "Before Oct 2025" if x < pd.Timestamp("2025-10-01")
    else "Oct 2025 onwards"
)

print(
    train.groupby("period")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n========== ANALYSIS COMPLETED ==========")