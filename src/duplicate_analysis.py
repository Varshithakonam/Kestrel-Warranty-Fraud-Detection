import pandas as pd

train = pd.read_csv("data/train.csv")

duplicates = train[
    train["claim_id"].duplicated(keep=False)
].copy()

grouped = duplicates.groupby("claim_id")

print("\n========== FINAL DUPLICATE CHECK ==========")

for col in train.columns:
    different = (grouped[col].nunique(dropna=False) > 1).sum()
    if different > 0:
        print(f"{col}: {different} claims have different values")

print("\n1. Submission date differences:")

duplicates["submitted_at"] = pd.to_datetime(
    duplicates["submitted_at"]
)

date_ranges = grouped["submitted_at"].agg(
    lambda x: (x.max() - x.min()).days
)

print(date_ranges.describe())

print("\n2. Source distribution:")
print(duplicates["source"].value_counts())

print("\n========== CHECK COMPLETED ==========")