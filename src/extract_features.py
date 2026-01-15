# extract_features.py
import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from tqdm import tqdm

# ---------------- SETTINGS ----------------
PREPROC_DIR = "dataset_preprocessed"   # input: preprocessed images
OUT_DIR = "features"                   # output: CSV files
IMG_SIZE = (128, 128)                  # images are already resized
CLASSES = ["healthy", "parkinson"]
# ------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

def extract_features(image_path):
    """Extract numeric features from one image"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    features = []

    # 1. Statistical features
    features.append(np.mean(img))           # mean pixel value
    features.append(np.std(img))            # standard deviation

    # 2. Edge features using Canny
    edges = cv2.Canny(img, 100, 200)
    features.append(np.mean(edges))         # mean of edge pixels
    features.append(np.std(edges))          # std of edge pixels

    # 3. HOG features (Histogram of Oriented Gradients)
    hog_features = hog(img, orientations=9, pixels_per_cell=(16,16),
                       cells_per_block=(2,2), block_norm='L2-Hys', visualize=False)
    features.extend(hog_features)

    return features

def process_split(split):
    data = []
    labels = []
    for cls in CLASSES:
        folder = os.path.join(PREPROC_DIR, split, cls)
        images = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"Extracting features for {split}/{cls} ({len(images)} images)...")
        for img_name in tqdm(images):
            img_path = os.path.join(folder, img_name)
            feat = extract_features(img_path)
            if feat is not None:
                data.append(feat)
                labels.append(cls)
    df = pd.DataFrame(data)
    df['label'] = labels
    out_file = os.path.join(OUT_DIR, f"{split}_features.csv")
    df.to_csv(out_file, index=False)
    print(f"Saved features to {out_file}")

# Process train and test splits
process_split("train")
process_split("test")

print("✅ Feature extraction completed. Check 'features/' folder.")
