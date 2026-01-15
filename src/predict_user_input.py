# predict_user_input.py
import cv2
import numpy as np
from skimage.feature import hog
import joblib
import os

# ---------------- SETTINGS ----------------
IMG_SIZE = (128, 128)
SCALER_PATH = os.path.join("features", "scaler.pkl")
SVM_MODEL_PATH = os.path.join("models", "svm_model.pkl")
RF_MODEL_PATH  = os.path.join("models", "rf_model.pkl")
# ------------------------------------------

# ---------------- Functions ----------------
def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img_resized = cv2.resize(img, IMG_SIZE)
    return img_resized

def extract_features(img):
    features = []
    # Statistical features
    features.append(np.mean(img))
    features.append(np.std(img))
    # Edge features
    edges = cv2.Canny(img, 100, 200)
    features.append(np.mean(edges))
    features.append(np.std(edges))
    # HOG features
    hog_features = hog(img, orientations=9, pixels_per_cell=(16,16),
                       cells_per_block=(2,2), block_norm='L2-Hys', visualize=False)
    features.extend(hog_features)
    return np.array(features).reshape(1, -1)

# ---------------- Load Scaler and Models ----------------
scaler = joblib.load(SCALER_PATH)
svm_model = joblib.load(SVM_MODEL_PATH)
rf_model  = joblib.load(RF_MODEL_PATH)

# ---------------- User Input ----------------
img_path = input("Enter path to the drawing image: ").strip()
img = preprocess_image(img_path)
if img is None:
    print("❌ Could not read the image. Check the path.")
    exit(0)

# Extract features
features = extract_features(img)

# Scale features
features_scaled = scaler.transform(features)

# Make predictions
svm_pred = svm_model.predict(features_scaled)[0]
rf_pred  = rf_model.predict(features_scaled)[0]

print("\n✅ Prediction Results:")
print(f"SVM predicts: {svm_pred}")
print(f"Random Forest predicts: {rf_pred}")
