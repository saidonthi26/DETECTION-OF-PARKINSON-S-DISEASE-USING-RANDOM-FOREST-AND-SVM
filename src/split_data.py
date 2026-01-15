# split_data.py
import os
import shutil
from sklearn.model_selection import train_test_split

# ---------------------- SETTINGS ----------------------
SRC = "dataset"            # Raw dataset folder (healthy & parkinson)
OUT = "dataset_split"      # Folder to create: train/test inside
TEST_RATIO = 0.2           # 20% for testing
CLASSES = ["healthy", "parkinson"]
# ------------------------------------------------------

# Prevent overwriting existing split
if os.path.exists(OUT):
    print(f"'{OUT}' already exists. Remove it first if you want to recreate.")
    exit(0)

# Create train/test folders
for split in ["train", "test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(OUT, split, cls), exist_ok=True)

# Split each class separately
for cls in CLASSES:
    class_path = os.path.join(SRC, cls)
    images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    images = [os.path.join(class_path, f) for f in images]

    train_files, test_files = train_test_split(images, test_size=TEST_RATIO, random_state=42, shuffle=True)

    for f in train_files:
        shutil.copy2(f, os.path.join(OUT, "train", cls, os.path.basename(f)))
    for f in test_files:
        shutil.copy2(f, os.path.join(OUT, "test", cls, os.path.basename(f)))

    print(f"Class '{cls}': train={len(train_files)}, test={len(test_files)}")

print("✅ Data split completed. Check the 'dataset_split' folder.")
