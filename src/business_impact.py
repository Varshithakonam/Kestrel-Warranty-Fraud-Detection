import pandas as pd

df = pd.read_csv("data/train_cleaned.csv")
df["submitted_at"] = pd.to_datetime(df["submitted_at"])

df["month"] = df["submitted_at"].dt.to_period("M")

for month, group in df.groupby("month"):
    top_40 = group.nlargest(40, "claim_amount_inr")
    fraud = top_40[top_40["is_fraud"] == 1]

    print(f"\nMonth: {month}")
    print("Claims reviewed:", len(top_40))
    print("Fraudulent claims found:", len(fraud))
    print("Fraud value identified: ₹",
          fraud["claim_amount_inr"].sum())