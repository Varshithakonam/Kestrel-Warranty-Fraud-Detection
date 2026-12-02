import pandas as pd
import os

# Project data folder
DATA_PATH = "data"

# Load datasets
train = pd.read_csv(os.path.join(DATA_PATH, "train.csv"))
test = pd.read_csv(os.path.join(DATA_PATH, "test_unlabelled.csv"))
products = pd.read_csv(os.path.join(DATA_PATH, "products.csv"))
partners = pd.read_csv(os.path.join(DATA_PATH, "partners.csv"))

print("\n========== KESTREL DATA ANALYSIS ==========")

print("\n1. TRAINING DATA SHAPE")
print(train.shape)

print("\n2. TEST DATA SHAPE")
print(test.shape)

print("\n3. TRAINING DATA COLUMNS")
print(train.columns.tolist())

print("\n4. MISSING VALUES")
print(train.isnull().sum())

print("\n5. FRAUD DISTRIBUTION")
print(train["is_fraud"].value_counts(dropna=False))

print("\n6. TRAINING DATA SAMPLE")
print(train.head())

print("\n7. PRODUCT DATA SHAPE")
print(products.shape)

print("\n8. PARTNER DATA SHAPE")
print(partners.shape)

print("\n========== ANALYSIS COMPLETED ==========")