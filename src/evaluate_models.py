# src/evaluate_models.py
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

FEATURES_DIR = "features"
MODELS_DIR = "models"

# Load scaled test features
test_df = pd.read_csv(f"{FEATURES_DIR}/test_features_scaled.csv")
X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]

# Load models
svm_model = joblib.load(f"{MODELS_DIR}/svm_model.pkl")
rf_model  = joblib.load(f"{MODELS_DIR}/rf_model.pkl")

# SVM evaluation
y_pred_svm = svm_model.predict(X_test)
print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print("SVM Report:\n", classification_report(y_test, y_pred_svm))

# Random Forest evaluation
y_pred_rf = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("RF Report:\n", classification_report(y_test, y_pred_rf))
