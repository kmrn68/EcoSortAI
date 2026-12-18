from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    ROOT / "ml" / "dataset" / "TrashNet"
    / "data" / "extracted" / "dataset-resized"
)

OUTPUT_DIR = ROOT / "ml" / "dataset" / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
RANDOM_STATE = 42

# Collect images
records = []

for class_dir in sorted(DATASET_DIR.iterdir()):

    if not class_dir.is_dir():
        continue

    for image_path in class_dir.rglob("*"):

        if image_path.suffix.lower() in IMAGE_EXTENSIONS:

            records.append({
                "filepath": str(image_path.relative_to(ROOT)),
                "label": class_dir.name
            })

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No images found!")

print("Total images:", len(df))

# First split: 70% train, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# Second split: 15% validation, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"]
)

# Save CSV manifests
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# Report
print("\n========== Dataset Split ==========")

for name, split in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name}: {len(split)} images")
    print(split["label"].value_counts().sort_index())

print("\nSaved files:")
print(" - train.csv")
print(" - validation.csv")
print(" - test.csv")

print("\nDataset splitting completed!")

