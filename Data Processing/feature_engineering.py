# ============================================================
# INSURANCE CLAIM FRAUD DETECTION
# FEATURE ENGINEERING
# ============================================================

import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

print("=" * 60)
print("FEATURE ENGINEERING STARTED")
print("=" * 60)

# ============================================================
# Load Dataset
# ============================================================

print("\nLoading Cleaned Dataset...")

df = pd.read_csv("Insurance_Cleaned.csv")

print("Dataset Loaded Successfully!")

# ============================================================
# Dataset Shape
# ============================================================

print("\nDataset Shape Before Feature Engineering:")

print(df.shape)

# ============================================================
# Drop Unnecessary Columns
# ============================================================

print("\nDropping Unnecessary Columns...")

drop_columns = [
    "Claim_ID",
    "Policy_Number",
    "Customer_ID",
    "Customer_Name",
    "FIR_Number",
    "Fraud_Risk_Score"
]

df.drop(columns=drop_columns, inplace=True)

print("Columns Dropped Successfully!")

# ============================================================
# Convert Date Columns
# ============================================================

print("\nConverting Date Columns...")

date_columns = [
    "Policy_Start_Date",
    "Policy_End_Date",
    "Accident_Date",
    "Claim_Date"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col])

print("Date Conversion Completed!")

# ============================================================
# Create New Features
# ============================================================

print("\nCreating New Features...")

# Policy Duration
df["Policy_Duration"] = (
    df["Policy_End_Date"] - df["Policy_Start_Date"]
).dt.days

# Claim Delay
df["Claim_Delay"] = (
    df["Claim_Date"] - df["Accident_Date"]
).dt.days

# Accident Month
df["Accident_Month"] = df["Accident_Date"].dt.month

# Accident Day
df["Accident_Day"] = df["Accident_Date"].dt.day

# Claim Month
df["Claim_Month"] = df["Claim_Date"].dt.month

print("New Features Created!")

# ============================================================
# Remove Original Date Columns
# ============================================================

print("\nRemoving Original Date Columns...")

df.drop(columns=date_columns, inplace=True)

print("Date Columns Removed!")

# ============================================================
# Encode Categorical Columns
# ============================================================

print("\nEncoding Categorical Columns...")

# Dictionary to store encoders
encoders = {}

categorical_columns = df.select_dtypes(include="object").columns

for col in categorical_columns:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(df[col])

    encoders[col] = encoder

print("Encoding Completed!")

# ============================================================
# Save Label Encoders
# ============================================================

joblib.dump(encoders, "label_encoders.pkl")

print("label_encoders.pkl Saved Successfully!")

# ============================================================
# Separate Features & Target
# ============================================================

print("\nSeparating Features and Target...")

X = df.drop("Fraud_Label", axis=1)

y = df["Fraud_Label"]

print("Features Shape :", X.shape)
print("Target Shape   :", y.shape)

# ============================================================
# Train Test Split
# ============================================================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Dataset Split Completed!")

# ============================================================
# Display Shapes
# ============================================================

print("\nTraining Features :", X_train.shape)
print("Testing Features  :", X_test.shape)

print("Training Labels   :", y_train.shape)
print("Testing Labels    :", y_test.shape)

# ============================================================
# Save Feature Engineered Dataset
# ============================================================

print("\nSaving Dataset...")

df.to_csv("Insurance_Feature_Engineered.csv", index=False)

print("Insurance_Feature_Engineered.csv Saved Successfully!")

# ============================================================
# Final Dataset Shape
# ============================================================

print("\nFinal Dataset Shape")

print(df.shape)

print("\nFirst Five Rows")

print(df.head())

print("\nColumns in Feature Engineered Dataset")

print(df.columns.tolist())

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
print("=" * 60)