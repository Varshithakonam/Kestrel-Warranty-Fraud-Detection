import pandas as pd

train = pd.read_csv("data/train_cleaned.csv")
partners = pd.read_csv("data/partners.csv")

data = train.merge(partners, on="partner_id", how="left")

# Calculate partner history using training records only
partner_stats = data.groupby("partner_id")["is_fraud"].agg(
    partner_claim_count="count",
    partner_fraud_count="sum"
)

partner_stats["partner_fraud_rate"] = (
    partner_stats["partner_fraud_count"] /
    partner_stats["partner_claim_count"]
)

print("\n========== PARTNER HISTORY ==========")

print("\nPartner statistics:")
print(partner_stats.describe())

print("\nTop partners by fraud rate (minimum 20 claims):")

reliable = partner_stats[
    partner_stats["partner_claim_count"] >= 20
]

print(
    reliable.sort_values(
        "partner_fraud_rate", ascending=False
    ).head(15)
)

print("\n========== ANALYSIS COMPLETED ==========")