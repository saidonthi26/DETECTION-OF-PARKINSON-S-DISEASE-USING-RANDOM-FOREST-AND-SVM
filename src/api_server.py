# api_server.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import joblib
from PIL import Image
import numpy as np
from io import BytesIO
from pathlib import Path
import mysql.connector
from datetime import datetime
import cv2
from skimage.feature import hog
import logging

# ------------------ FastAPI setup ------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ Paths ------------------
BASE_DIR = Path(__file__).resolve().parent.parent
SVM_MODEL_PATH = BASE_DIR / "models" / "svm_model.pkl"
RF_MODEL_PATH  = BASE_DIR / "models" / "rf_model.pkl"
SCALER_PATH    = BASE_DIR / "features" / "scaler.pkl"

# ------------------ Load models & scaler ------------------
try:
    svm_model = joblib.load(SVM_MODEL_PATH)
    rf_model  = joblib.load(RF_MODEL_PATH)
    scaler    = joblib.load(SCALER_PATH)
except Exception as e:
    logging.error(f"Failed to load models/scaler: {e}")
    svm_model = rf_model = scaler = None

# ------------------ Feature extraction function ------------------
def extract_features_from_image(img: np.ndarray):
    """
    img: grayscale 2D np.array of size 128x128
    returns: 1D np.array of features (1768 features)
    """
    features = []

    # 1. Statistical features
    features.append(np.mean(img))
    features.append(np.std(img))

    # 2. Edge features using Canny
    edges = cv2.Canny(img, 100, 200)
    features.append(np.mean(edges))
    features.append(np.std(edges))

    # 3. HOG features
    hog_features = hog(
        img,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False
    )
    features.extend(hog_features)

    return np.array(features).reshape(1, -1)

# ------------------ Prediction endpoint ------------------
@app.post("/predict/")
async def predict_image(
    file: UploadFile = File(...),
    model_name: str = Form(...),
    user_name: str = Form("Guest")
):
    if svm_model is None or rf_model is None or scaler is None:
        return {"error": "Models or scaler not loaded on server."}

    # 1️⃣ Load image
    contents = await file.read()
    img = Image.open(BytesIO(contents)).convert("L")  # grayscale
    img = img.resize((128, 128))
    img_array = np.array(img).astype(np.uint8)

    # 2️⃣ Extract features
    features = extract_features_from_image(img_array)

    # 3️⃣ Scale features
    features_scaled = scaler.transform(features)

    # 4️⃣ Predict
    if model_name.lower() == "svm":
        pred = svm_model.predict(features_scaled)[0]
        accuracy = 94.5  # replace with actual SVM accuracy
    else:
        pred = rf_model.predict(features_scaled)[0]
        accuracy = 92.0  # replace with actual RF accuracy

    label = "Parkinson" if pred == 1 else "Healthy"

    # 5️⃣ Save prediction to MySQL
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="Donthi@2652",
            database="parkinsons_db"
        )
        cursor = conn.cursor()
        sql = """
            INSERT INTO predictions
            (user_name, image_name, prediction, model_used, model_accuracy, timestamp)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        values = (user_name, file.filename, label, model_name, accuracy, datetime.now())
        cursor.execute(sql, values)
        conn.commit()
        conn.close()
    except Exception as e:
        logging.warning(f"Could not save prediction to DB: {e}")

    # 6️⃣ Return result
    return {"prediction": label, "model": model_name, "user": user_name, "accuracy": accuracy}
