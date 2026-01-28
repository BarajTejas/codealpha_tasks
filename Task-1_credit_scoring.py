# CREDIT SCORING MODEL
# ==============================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# STEP 1: CREATE / LOAD DATASET
# ------------------------------

data = {
    'income': [50000, 30000, 70000, 20000, 90000, 45000, 60000, 25000],
    'debts': [10000, 15000, 5000, 20000, 3000, 12000, 8000, 18000],
    'payment_history': [1, 0, 1, 0, 1, 1, 1, 0],  # 1 = good, 0 = bad
    'credit_utilization': [0.3, 0.8, 0.2, 0.9, 0.1, 0.4, 0.25, 0.85],
    'creditworthy': [1, 0, 1, 0, 1, 1, 1, 0]  # Target
}

df = pd.DataFrame(data)

print("\nDataset Preview:\n", df.head())

# STEP 2: FEATURE ENGINEERING
# ------------------------------

df['debt_income_ratio'] = df['debts'] / df['income']

X = df.drop('creditworthy', axis=1)
y = df['creditworthy']

# STEP 3: TRAIN-TEST SPLIT
# ------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# STEP 4: FEATURE SCALING
# ------------------------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# MODEL 1: LOGISTIC REGRESSION
# =====================================================

lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)
y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

print("\n=== Logistic Regression Results ===")
print("Accuracy :", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))
print("Recall   :", recall_score(y_test, y_pred_lr))
print("F1 Score :", f1_score(y_test, y_pred_lr))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_lr))
print("\nClassification Report:\n", classification_report(y_test, y_pred_lr))

# MODEL 2: RANDOM FOREST
# =====================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

print("\n=== Random Forest Results ===")
print("Accuracy :", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall   :", recall_score(y_test, y_pred_rf))
print("F1 Score :", f1_score(y_test, y_pred_rf))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

# FINAL OUTPUT
# ------------------------------
print("\nCredit Scoring Model execution completed successfully.")
