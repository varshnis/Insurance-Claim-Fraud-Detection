import pandas as pd
import numpy as np

print("=" * 60)
print("PROGRAM STARTED")
print("=" * 60)

# ==========================================
# Load Dataset
# ==========================================

print("Reading CSV file...")

try:
    df = pd.read_csv("TamilNadu_Insurance_Claim_Fraud_Dataset_5000.csv")
    print("CSV Loaded Successfully!\n")
except FileNotFoundError:
    print("ERROR: CSV file not found.")
    print("Make sure 'TamilNadu_Insurance_Claim_Fraud_Dataset_5000.csv'")
    print("is in the same folder as cleaning.py")
    exit()

# ==========================================
# Dataset Information
# ==========================================

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nDataset Info:")
df.info()

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# Missing Values
# ==========================================

print("\n" + "=" * 60)
print("CHECKING MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())

# ==========================================
# Duplicate Records
# ==========================================

print("\nChecking Duplicate Records...")

duplicates = df.duplicated().sum()

print("Duplicate Rows :", duplicates)

if duplicates > 0:
    df.drop_duplicates(inplace=True)
    print("Duplicate rows removed.")
else:
    print("No duplicate rows found.")

# ==========================================
# Remove Extra Spaces
# ==========================================

print("\nRemoving Extra Spaces...")

text_columns = df.select_dtypes(include="object").columns

for col in text_columns:
    df[col] = df[col].astype(str).str.strip()

print("Completed.")

# ==========================================
# Standardize Yes/No Columns
# ==========================================

print("\nStandardizing Yes/No values...")

yes_no_columns = [
    "Police_Report",
    "Previous_Fraud_History",
    "Investigator_Assigned"
]

for col in yes_no_columns:
    if col in df.columns:
        df[col] = df[col].str.title()

print("Completed.")

# ==========================================
# Convert Date Columns
# ==========================================

print("\nConverting Date Columns...")

date_columns = [
    "Policy_Start_Date",
    "Policy_End_Date",
    "Accident_Date",
    "Claim_Date"
]

for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

print("Completed.")

# ==========================================
# Invalid Dates
# ==========================================

print("\nChecking Invalid Dates...")

invalid_dates = df[df["Claim_Date"] < df["Accident_Date"]]

print("Invalid Date Records :", len(invalid_dates))

# ==========================================
# FIR Number
# ==========================================

print("\nUpdating FIR Numbers...")

df.loc[df["Police_Report"] == "No", "FIR_Number"] = "Not Available"

print("Completed.")

# ==========================================
# Numeric Columns
# ==========================================

print("\nConverting Numeric Columns...")

numeric_columns = [
    "Age",
    "Annual_Income",
    "Premium_Amount",
    "Coverage_Amount",
    "Vehicle_Year",
    "Vehicle_Value",
    "Days_to_Report",
    "Witness_Count",
    "Repair_Cost",
    "Medical_Cost",
    "Total_Claim_Amount",
    "Previous_Claims",
    "Fraud_Risk_Score",
    "Fraud_Label"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

print("Completed.")

# ==========================================
# Fill Missing Numeric Values
# ==========================================

print("\nFilling Missing Numeric Values...")

for col in numeric_columns:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

print("Completed.")

# ==========================================
# Remove Invalid Age
# ==========================================

print("\nRemoving Invalid Age Records...")

df = df[(df["Age"] >= 18) & (df["Age"] <= 80)]

print("Completed.")

# ==========================================
# Remove Negative Values
# ==========================================

print("\nChecking Negative Monetary Values...")

money_columns = [
    "Premium_Amount",
    "Coverage_Amount",
    "Vehicle_Value",
    "Repair_Cost",
    "Medical_Cost",
    "Total_Claim_Amount"
]

for col in money_columns:
    if col in df.columns:
        df = df[df[col] >= 0]

print("Completed.")

# ==========================================
# Fraud Distribution
# ==========================================

print("\n" + "=" * 60)
print("FRAUD LABEL DISTRIBUTION")
print("=" * 60)

print(df["Fraud_Label"].value_counts())

print("\nFraud Percentage")

print((df["Fraud_Label"].value_counts(normalize=True) * 100).round(2))

# ==========================================
# Final Missing Values
# ==========================================

print("\nRemaining Missing Values")

print(df.isnull().sum())

# ==========================================
# Save Dataset
# ==========================================

print("\nSaving Cleaned Dataset...")

df.to_csv("Insurance_Cleaned.csv", index=False)

print("Insurance_Cleaned.csv Saved Successfully!")

# ==========================================
# Final Shape
# ==========================================

print("\nFinal Dataset Shape")

print(df.shape)

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED SUCCESSFULLY")
print("=" * 60)