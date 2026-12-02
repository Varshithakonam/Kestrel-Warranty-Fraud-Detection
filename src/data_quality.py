import pandas as pd

# Load training dataset
train = pd.read_csv("data/train.csv")

# Remove undecided claims for target analysis
labelled = train.dropna(subset=["is_fraud"]).copy()

print("\n========== DATA QUALITY REPORT ==========")

# Fraud percentage
fraud_count = (labelled["is_fraud"] == 1).sum()
genuine_count = (labelled["is_fraud"] == 0).sum()

total = len(labelled)

print("\n1. LABELLED RECORDS:", total)

print("Fraudulent claims:", fraud_count)
print("Genuine claims:", genuine_count)

print("Fraud percentage:",
      round(fraud_count / total * 100, 2), "%")

# Duplicate claim IDs
print("\n2. DUPLICATE CLAIM IDs")

print(train["claim_id"].duplicated().sum())

# Missing values
print("\n3. MISSING VALUES")

print(train.isnull().sum())

# Fraud by claim amount
print("\n4. AVERAGE CLAIM AMOUNT")

print(labelled.groupby("is_fraud")["claim_amount_inr"].mean())

# Fraud by partner inspection
print("\n5. FRAUD BY PARTNER INSPECTION")

print(
    labelled.groupby("partner_inspected")["is_fraud"].mean()
)

# Fraud by photo attachment
print("\n6. FRAUD BY PHOTO ATTACHMENT")

print(
    labelled.groupby("photo_attached")["is_fraud"].mean()
)

print("\n========== REPORT COMPLETED ==========")