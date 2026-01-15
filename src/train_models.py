# train_models.py
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# ---------------- SETTINGS ----------------
FEATURES_DIR = "features"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

TRAIN_CSV = os.path.join(FEATURES_DIR, "train_features_scaled.csv")
TEST_CSV  = os.path.join(FEATURES_DIR, "test_features_scaled.csv")
# ------------------------------------------

# Load scaled features
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

X_train = train_df.drop("label", axis=1)
y_train = train_df["label"]

X_test  = test_df.drop("label", axis=1)
y_test  = test_df["label"]

# ------------------- SVM -------------------
print("Training SVM...")
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale')  # you can tune C/gamma
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))
print("SVM Classification Report:\n", classification_report(y_test, y_pred_svm))

# Save SVM model
joblib.dump(svm_model, os.path.join(MODELS_DIR, "svm_model.pkl"))
print("SVM model saved to models/svm_model.pkl")

# ---------------- Random Forest ----------------
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred_rf))

# Save Random Forest model
joblib.dump(rf_model, os.path.join(MODELS_DIR, "rf_model.pkl"))
print("Random Forest model saved to models/rf_model.pkl")
