# ============================================================
# INSURANCE CLAIM FRAUD DETECTION
# MACHINE LEARNING MODEL
# PART 1
# ============================================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

print("="*60)
print("MACHINE LEARNING MODEL")
print("="*60)

# ============================================================
# Load Dataset
# ============================================================

print("\nLoading Dataset...")

df = pd.read_csv("Insurance_Feature_Engineered.csv")

print("Dataset Loaded Successfully!")

# ============================================================
# Dataset Shape
# ============================================================

print("\nDataset Shape")

print(df.shape)

# ============================================================
# Features & Target
# ============================================================

print("\nSeparating Features and Target...")

X = df.drop("Fraud_Label", axis=1)

y = df["Fraud_Label"]

joblib.dump(list(X.columns), "feature_columns.pkl")

print("feature_columns.pkl Saved Successfully!")

print("Features :", X.shape)
print("Target   :", y.shape)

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

print("Training Features :", X_train.shape)
print("Testing Features  :", X_test.shape)

print("Training Labels   :", y_train.shape)
print("Testing Labels    :", y_test.shape)

# ============================================================
# Evaluation Function
# ============================================================

def evaluate_model(model_name, model):

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    precision = precision_score(y_test, prediction)

    recall = recall_score(y_test, prediction)

    f1 = f1_score(y_test, prediction)

    roc = roc_auc_score(y_test, prediction)

    print("\n" + "="*60)

    print(model_name)

    print("="*60)

    print("Accuracy :", round(accuracy,4))

    print("Precision:", round(precision,4))

    print("Recall   :", round(recall,4))

    print("F1 Score :", round(f1,4))

    print("ROC AUC  :", round(roc,4))

    print("\nConfusion Matrix")

    print(confusion_matrix(y_test,prediction))

    print("\nClassification Report")

    print(classification_report(y_test,prediction))

    return accuracy
# ============================================================
# PART 2
# Logistic Regression & Decision Tree
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Dictionary to store model accuracies
model_scores = {}

# ============================================================
# Logistic Regression
# ============================================================

print("\nTraining Logistic Regression...")

logistic_model = LogisticRegression(max_iter=1000, random_state=42)

logistic_model.fit(X_train, y_train)

accuracy = evaluate_model("Logistic Regression", logistic_model)

model_scores["Logistic Regression"] = accuracy

# ============================================================
# Decision Tree
# ============================================================

print("\nTraining Decision Tree...")

decision_tree = DecisionTreeClassifier(
    random_state=42
)

decision_tree.fit(X_train, y_train)

accuracy = evaluate_model("Decision Tree", decision_tree)

model_scores["Decision Tree"] = accuracy

# ============================================================
# Current Model Comparison
# ============================================================

print("\n" + "="*60)
print("CURRENT MODEL COMPARISON")
print("="*60)

for model, score in model_scores.items():
    print(f"{model:<25} Accuracy : {score:.4f}")

# ============================================================
# PART 3
# Random Forest & XGBoost
# ============================================================

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ============================================================
# Random Forest
# ============================================================

print("\nTraining Random Forest...")

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

accuracy = evaluate_model("Random Forest", random_forest)

model_scores["Random Forest"] = accuracy

# ============================================================
# XGBoost
# ============================================================

print("\nTraining XGBoost...")

xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

accuracy = evaluate_model("XGBoost", xgb_model)

model_scores["XGBoost"] = accuracy

# ============================================================
# Updated Model Comparison
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

for model, score in model_scores.items():
    print(f"{model:<25} Accuracy : {score:.4f}")

# ============================================================
# PART 4
# Compare Models & Save Best Model
# ============================================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# ------------------------------------------------------------
# Create Comparison Table
# ------------------------------------------------------------

comparison_df = pd.DataFrame({
    "Model": list(model_scores.keys()),
    "Accuracy": list(model_scores.values())
})

comparison_df = comparison_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n" + "="*60)
print("MODEL COMPARISON TABLE")
print("="*60)

print(comparison_df)

# ------------------------------------------------------------
# Best Model
# ------------------------------------------------------------

best_model_name = comparison_df.iloc[0]["Model"]

print("\nBest Model :", best_model_name)

# ------------------------------------------------------------
# Select Model Object
# ------------------------------------------------------------

if best_model_name == "Logistic Regression":
    best_model = logistic_model

elif best_model_name == "Decision Tree":
    best_model = decision_tree

elif best_model_name == "Random Forest":
    best_model = random_forest

else:
    best_model = xgb_model

# ------------------------------------------------------------
# Save Best Model
# ------------------------------------------------------------
import os

os.makedirs("ML_Outputs", exist_ok=True)
joblib.dump(best_model, "ML_Outputs/fraud_model.pkl")

# Save Feature Column Order
joblib.dump(list(X.columns), "ML_Outputs/feature_columns.pkl")

print("\nBest Model Saved Successfully!")
print("File Name : fraud_model.pkl")

print("Feature Columns Saved Successfully!")
print("File Name : feature_columns.pkl")
# ------------------------------------------------------------
# Save Comparison Table
# ------------------------------------------------------------

comparison_df.to_csv(
    "Model_Comparison.csv",
    index=False
)

print("Comparison Table Saved!")

# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------

prediction = best_model.predict(X_test)

cm = confusion_matrix(y_test, prediction)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Genuine","Fraud"],
    yticklabels=["Genuine","Fraud"]
)

plt.title(f"Confusion Matrix ({best_model_name})")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.show()

print("\n" + "="*60)
print("MACHINE LEARNING COMPLETED SUCCESSFULLY")
print("="*60)