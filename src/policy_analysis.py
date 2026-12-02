import pandas as pd

train = pd.read_csv("data/train_cleaned.csv")

train["submitted_at"] = pd.to_datetime(train["submitted_at"])

# Divide claims by policy period
train["policy_period"] = train["submitted_at"].apply(
    lambda x: "Before May 2026"
    if x < pd.Timestamp("2026-05-01")
    else "May 2026 onwards"
)

# Divide claims by amount
train["claim_category"] = train["claim_amount_inr"].apply(
    lambda x: "Below ₹2000" if x < 2000 else "₹2000 or above"
)

print("\n========== POLICY IMPACT ANALYSIS ==========")

print("\n1. Claims before and after policy change:")
print(
    train.groupby("policy_period")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n2. Fraud by claim amount:")
print(
    train.groupby("claim_category")["is_fraud"]
    .agg(["count", "sum", "mean"])
)

print("\n3. Fraud by policy period and claim amount:")
print(
    train.groupby(
        ["policy_period", "claim_category"]
    )["is_fraud"].agg(["count", "sum", "mean"])
)

print("\n4. Inspection rates by policy period:")
print(
    pd.crosstab(
        train["policy_period"],
        train["partner_inspected"],
        normalize="index"
    ).round(3)
)

print("\n========== ANALYSIS COMPLETED ==========")