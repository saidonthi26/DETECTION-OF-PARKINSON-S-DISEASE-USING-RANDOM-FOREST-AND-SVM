# preprocess_data.py
import os
import cv2
from tqdm import tqdm

# ---------------- SETTINGS ----------------
SRC_SPLIT = "dataset_split"           # input: train/test split folder
OUT_PREPROC = "dataset_preprocessed"  # output: preprocessed images
IMG_SIZE = (128, 128)                 # size to resize images
CLASSES = ["healthy", "parkinson"]
# ------------------------------------------

# Create output folders
for split in ["train", "test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(OUT_PREPROC, split, cls), exist_ok=True)

# Function to preprocess a single image
def preprocess_image(img_path):
    # Read image in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    # Resize to fixed size
    img_resized = cv2.resize(img, IMG_SIZE)
    return img_resized

# Loop over train/test and classes
for split in ["train", "test"]:
    for cls in CLASSES:
        src_dir = os.path.join(SRC_SPLIT, split, cls)
        out_dir = os.path.join(OUT_PREPROC, split, cls)
        images = [f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        
        print(f"Preprocessing {len(images)} images for {split}/{cls} ...")
        for img_name in tqdm(images):
            img_path = os.path.join(src_dir, img_name)
            preproc_img = preprocess_image(img_path)
            if preproc_img is not None:
                # Save preprocessed image to output folder (same name)
                cv2.imwrite(os.path.join(out_dir, img_name), preproc_img)

print("✅ Preprocessing completed. Check 'dataset_preprocessed' folder.")
