# ==========================================
# Insurance Claim Fraud Detection
# Data Understanding
# ==========================================

import pandas as pd

print("=" * 60)
print("DATA UNDERSTANDING STARTED")
print("=" * 60)

# ------------------------------------------
# Load Dataset
# ------------------------------------------

print("\nLoading Dataset...")

df = pd.read_csv("Insurance_Cleaned.csv")

print("Dataset Loaded Successfully!")

# ------------------------------------------
# Dataset Shape
# ------------------------------------------

print("\n" + "=" * 60)
print("1. DATASET SHAPE")
print("=" * 60)

print("Rows   :", df.shape[0])
print("Columns:", df.shape[1])

# ------------------------------------------
# Column Names
# ------------------------------------------

print("\n" + "=" * 60)
print("2. COLUMN NAMES")
print("=" * 60)

for col in df.columns:
    print(col)

# ------------------------------------------
# Data Types
# ------------------------------------------

print("\n" + "=" * 60)
print("3. DATA TYPES")
print("=" * 60)

print(df.dtypes)

# ------------------------------------------
# Dataset Information
# ------------------------------------------

print("\n" + "=" * 60)
print("4. DATASET INFORMATION")
print("=" * 60)

df.info()

# ------------------------------------------
# First Five Rows
# ------------------------------------------

print("\n" + "=" * 60)
print("5. FIRST FIVE RECORDS")
print("=" * 60)

print(df.head())

# ------------------------------------------
# Last Five Rows
# ------------------------------------------

print("\n" + "=" * 60)
print("6. LAST FIVE RECORDS")
print("=" * 60)

print(df.tail())

# ------------------------------------------
# Statistical Summary
# ------------------------------------------

print("\n" + "=" * 60)
print("7. STATISTICAL SUMMARY")
print("=" * 60)

print(df.describe())

# ------------------------------------------
# Missing Values
# ------------------------------------------

print("\n" + "=" * 60)
print("8. MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())

# ------------------------------------------
# Duplicate Records
# ------------------------------------------

print("\n" + "=" * 60)
print("9. DUPLICATE RECORDS")
print("=" * 60)

print("Duplicate Rows :", df.duplicated().sum())

# ------------------------------------------
# Unique Values
# ------------------------------------------

print("\n" + "=" * 60)
print("10. UNIQUE VALUES")
print("=" * 60)

print(df.nunique())

# ------------------------------------------
# Fraud Distribution
# ------------------------------------------

print("\n" + "=" * 60)
print("11. FRAUD LABEL DISTRIBUTION")
print("=" * 60)

print(df["Fraud_Label"].value_counts())

print("\nFraud Percentage")

print((df["Fraud_Label"].value_counts(normalize=True) * 100).round(2))

# ------------------------------------------
# Numerical Columns
# ------------------------------------------

print("\n" + "=" * 60)
print("12. NUMERICAL COLUMNS")
print("=" * 60)

print(df.select_dtypes(include=["int64", "float64"]).columns.tolist())

# ------------------------------------------
# Categorical Columns
# ------------------------------------------

print("\n" + "=" * 60)
print("13. CATEGORICAL COLUMNS")
print("=" * 60)

print(df.select_dtypes(include=["object"]).columns.tolist())

# ------------------------------------------
# Sample Values
# ------------------------------------------

print("\n" + "=" * 60)
print("14. SAMPLE VALUES")
print("=" * 60)

categorical_columns = df.select_dtypes(include=["object"]).columns

for col in categorical_columns:
    print(f"\n{col}:")
    print(df[col].unique()[:10])

# ------------------------------------------
# Dataset Memory Usage
# ------------------------------------------

print("\n" + "=" * 60)
print("15. MEMORY USAGE")
print("=" * 60)

memory = df.memory_usage(deep=True).sum() / (1024 * 1024)

print(f"Memory Usage: {memory:.2f} MB")

print("\n" + "=" * 60)
print("DATA UNDERSTANDING COMPLETED")
print("=" * 60)