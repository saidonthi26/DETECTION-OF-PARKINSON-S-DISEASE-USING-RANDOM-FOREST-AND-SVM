# scale_features.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ---------------- SETTINGS ----------------
FEATURES_DIR = "features"
TRAIN_CSV = os.path.join(FEATURES_DIR, "train_features.csv")
TEST_CSV = os.path.join(FEATURES_DIR, "test_features.csv")
SCALER_FILE = os.path.join(FEATURES_DIR, "scaler.pkl")
# ------------------------------------------

# Load CSVs
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)

# Separate features and labels
X_train = train_df.drop("label", axis=1) 
y_train = train_df["label"]

X_test  = test_df.drop("label", axis=1)
y_test  = test_df["label"]

# Create scaler and fit on training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Save scaled features back to CSV
train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
train_scaled_df["label"] = y_train.values
train_scaled_df.to_csv(os.path.join(FEATURES_DIR, "train_features_scaled.csv"), index=False)

test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)
test_scaled_df["label"] = y_test.values
test_scaled_df.to_csv(os.path.join(FEATURES_DIR, "test_features_scaled.csv"), index=False)

# Save the scaler for future use
joblib.dump(scaler, SCALER_FILE)

print("✅ Scaling completed.")
print(f"Scaled train features saved to: {FEATURES_DIR}/train_features_scaled.csv")
print(f"Scaled test features saved to: {FEATURES_DIR}/test_features_scaled.csv")
print(f"Scaler saved to: {FEATURES_DIR}/scaler.pkl")
