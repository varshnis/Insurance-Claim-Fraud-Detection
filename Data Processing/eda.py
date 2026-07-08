# ============================================================
# INSURANCE CLAIM FRAUD DETECTION
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

sns.set_style("whitegrid")

output_folder = "EDA_Images"
os.makedirs(output_folder, exist_ok=True)

# ------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------

print("=" * 60)
print("LOADING CLEANED DATASET")
print("=" * 60)

df = pd.read_csv("Insurance_Cleaned.csv")

print("\nDataset Loaded Successfully!\n")

# ------------------------------------------------------------
# Basic Information
# ------------------------------------------------------------

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("\nShape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())

# ------------------------------------------------------------
# Function to Save Graph
# ------------------------------------------------------------

def save_plot(name):
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, name), dpi=300)
    plt.show()

# ============================================================
# 1. Fraud Distribution
# ============================================================

plt.figure(figsize=(6,5))

sns.countplot(data=df, x="Fraud_Label")

plt.title("Fraud Distribution")
plt.xlabel("Fraud Label")
plt.ylabel("Count")

save_plot("01_Fraud_Distribution.png")

# ============================================================
# 2. Age Distribution
# ============================================================

plt.figure(figsize=(8,5))

plt.hist(df["Age"], bins=20)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

save_plot("02_Age_Distribution.png")

# ============================================================
# 3. Claim Amount Distribution
# ============================================================

plt.figure(figsize=(8,5))

plt.hist(df["Total_Claim_Amount"], bins=30)

plt.title("Total Claim Amount Distribution")
plt.xlabel("Claim Amount")
plt.ylabel("Frequency")

save_plot("03_Claim_Amount.png")

# ============================================================
# 4. Premium Amount Distribution
# ============================================================

plt.figure(figsize=(8,5))

plt.hist(df["Premium_Amount"], bins=25)

plt.title("Premium Amount Distribution")

save_plot("04_Premium_Distribution.png")

# ============================================================
# 5. Vehicle Value Distribution
# ============================================================

plt.figure(figsize=(8,5))

plt.hist(df["Vehicle_Value"], bins=25)

plt.title("Vehicle Value Distribution")

save_plot("05_Vehicle_Value.png")

# ============================================================
# 6. District Wise Claims
# ============================================================

plt.figure(figsize=(10,6))

sns.countplot(
    data=df,
    y="District",
    order=df["District"].value_counts().index
)

plt.title("District Wise Claims")

save_plot("06_District_Claims.png")

# ============================================================
# 7. Vehicle Brand Distribution
# ============================================================

plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x="Vehicle_Brand",
    order=df["Vehicle_Brand"].value_counts().index
)

plt.xticks(rotation=45)

plt.title("Vehicle Brand Distribution")

save_plot("07_Vehicle_Brand.png")

# ============================================================
# 8. Policy Type
# ============================================================

plt.figure(figsize=(7,5))

sns.countplot(
    data=df,
    x="Policy_Type",
    order=df["Policy_Type"].value_counts().index
)

plt.title("Policy Type Distribution")

save_plot("08_Policy_Type.png")

# ============================================================
# 9. Weather
# ============================================================

plt.figure(figsize=(7,5))

sns.countplot(
    data=df,
    x="Weather",
    order=df["Weather"].value_counts().index
)

plt.title("Weather Distribution")

save_plot("09_Weather.png")

# ============================================================
# 10. Road Type
# ============================================================

plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x="Road_Type",
    order=df["Road_Type"].value_counts().index
)

plt.title("Road Type Distribution")

save_plot("10_Road_Type.png")

# ============================================================
# 11. Gender Distribution
# ============================================================

plt.figure(figsize=(5,5))

sns.countplot(data=df, x="Gender")

plt.title("Gender Distribution")

save_plot("11_Gender.png")

# ============================================================
# 12. Fraud vs Claim Amount
# ============================================================

plt.figure(figsize=(7,5))

sns.boxplot(
    data=df,
    x="Fraud_Label",
    y="Total_Claim_Amount"
)

plt.title("Fraud vs Claim Amount")

save_plot("12_Fraud_vs_Claim.png")

# ============================================================
# 13. Fraud vs Age
# ============================================================

plt.figure(figsize=(7,5))

sns.boxplot(
    data=df,
    x="Fraud_Label",
    y="Age"
)

plt.title("Fraud vs Age")

save_plot("13_Fraud_vs_Age.png")

# ============================================================
# 14. Fraud by Policy Type
# ============================================================

plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    x="Policy_Type",
    hue="Fraud_Label"
)

plt.title("Fraud by Policy Type")

save_plot("14_Fraud_Policy.png")

# ============================================================
# 15. Correlation Heatmap
# ============================================================

plt.figure(figsize=(12,8))

numeric = df.select_dtypes(include=["int64","float64"])

sns.heatmap(
    numeric.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

save_plot("15_Correlation.png")

# ============================================================
# 16. Top Occupations
# ============================================================

plt.figure(figsize=(8,5))

sns.countplot(
    data=df,
    y="Occupation",
    order=df["Occupation"].value_counts().index
)

plt.title("Occupation Distribution")

save_plot("16_Occupation.png")

# ============================================================
# 17. Previous Claims Distribution
# ============================================================

plt.figure(figsize=(7,5))

sns.countplot(data=df, x="Previous_Claims")

plt.title("Previous Claims")

save_plot("17_Previous_Claims.png")

# ============================================================
# Final Summary
# ============================================================

print("\n" + "="*60)
print("EDA COMPLETED SUCCESSFULLY")
print("="*60)

print("\nGraphs Saved In Folder : EDA_Images")

print("\nFraud Distribution")
print(df["Fraud_Label"].value_counts())

print("\nDistrict Wise Claims")
print(df["District"].value_counts())

print("\nVehicle Brand Distribution")
print(df["Vehicle_Brand"].value_counts())

print("\nPolicy Type Distribution")
print(df["Policy_Type"].value_counts())

print("\nWeather Distribution")
print(df["Weather"].value_counts())

print("\nEDA FINISHED")