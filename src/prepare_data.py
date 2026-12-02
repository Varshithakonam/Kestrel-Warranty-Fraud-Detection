import pandas as pd

# Load original training data
train = pd.read_csv("data/train.csv")

print("\n========== DATA PREPARATION ==========")

print("\nOriginal training shape:", train.shape)

# Remove records without confirmed fraud labels
train = train.dropna(subset=["is_fraud"]).copy()

print("After removing undecided labels:", train.shape)

# Sort by submission date
train["submitted_at"] = pd.to_datetime(train["submitted_at"])

train = train.sort_values("submitted_at")

# Keep one record per claim ID
train = train.drop_duplicates(
    subset=["claim_id"],
    keep="last"
).copy()

print("After removing duplicate claims:", train.shape)

print("\nFraud distribution:")
print(train["is_fraud"].value_counts())

print("\nFraud percentage:")
print(round(train["is_fraud"].mean() * 100, 2), "%")

# Save cleaned dataset
train.to_csv("data/train_cleaned.csv", index=False)

print("\nCleaned dataset saved to data/train_cleaned.csv")

print("\n========== PREPARATION COMPLETED ==========")