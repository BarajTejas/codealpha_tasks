# DISEASE PREDICTION FROM SYNTHETIC MEDICAL DATA
# ==========================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# STEP 1: GENERATE SYNTHETIC DATA
# -------------------------------

np.random.seed(42)

num_samples = 1000  # Number of patients
num_features = 8    # Example features: age, BP, cholesterol, glucose, etc.

# Random features (age, blood pressure, cholesterol, glucose, BMI, heart rate, etc.)
X = np.random.rand(num_samples, num_features) * 100

# Generate synthetic target (0 = healthy, 1 = disease)
# Example logic: higher sum of features → more chance of disease
y = (X.sum(axis=1) + np.random.randn(num_samples) * 10 > 400).astype(int)

# Convert to DataFrame for better readability
columns = ['age', 'bp', 'cholesterol', 'glucose', 'bmi', 'heart_rate', 'symptom1', 'symptom2']
df = pd.DataFrame(X, columns=columns)
df['disease'] = y

print("\nSynthetic Dataset Preview:\n", df.head())

# STEP 2: PREPROCESSING
# -------------------------------

X = df.drop('disease', axis=1).values
y = df['disease'].values

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# STEP 3: DEFINE MODELS
# -------------------------------

models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

# STEP 4: TRAIN & EVALUATE
# -------------------------------

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    print(f"\n=== {name} ===")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))
    if y_prob is not None:
        print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# STEP 5: PREDICTION FUNCTION
# -------------------------------

def predict_disease(patient_data, model_name="Random Forest"):
    """
    patient_data: list or array of feature values (length = num_features)
    model_name: choose from ["Logistic Regression", "Random Forest", "SVM", "XGBoost"]
    """
    if model_name not in models:
        raise ValueError("Invalid model name. Choose from: " + ", ".join(models.keys()))
    
    model = models[model_name]
    data_scaled = scaler.transform([patient_data])
    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][1] if hasattr(model, "predict_proba") else None
    return prediction, probability

# Example usage
sample_patient = X_test[0]
pred, prob = predict_disease(sample_patient, model_name="Random Forest")
print(f"\nSample Prediction: {pred} (Probability: {prob:.2f})")

print("\nDisease Prediction Model with NumPy synthetic dataset completed successfully.")
