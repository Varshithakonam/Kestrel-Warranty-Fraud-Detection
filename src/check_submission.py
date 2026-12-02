import pandas as pd

submission = pd.read_csv("outputs/submission.csv")
sample = pd.read_csv("data/sample_submission.csv")

print("\n========== SUBMISSION CHECK ==========")

print("Submission shape:", submission.shape)
print("Expected rows:", len(sample))

print("\nColumn names:")
print(submission.columns.tolist())

print("\nMissing values:")
print(submission.isnull().sum())

print("\nDuplicate claim IDs:", submission["claim_id"].duplicated().sum())

print("\nScore range:")
print(submission["score"].min(), "to", submission["score"].max())

print("\nValid scores:",
      submission["score"].between(0, 1).all())

print("\nClaim IDs match sample:",
      submission["claim_id"].equals(sample["claim_id"]))

print("\n========== CHECK COMPLETED ==========")