from pathlib import Path
from collections import Counter
import random

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError

# ==================================================
# 1. Configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT
    / "ml"
    / "dataset"
    / "TrashNet"
    / "data"
    / "extracted"
    / "dataset-resized"
)

REPORT_DIR = PROJECT_ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SAMPLES_PER_CLASS = 4
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ==================================================
# 2. Dataset Validation
# ==================================================

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_DIR}"
    )

class_dirs = sorted(
    p for p in DATASET_DIR.iterdir() if p.is_dir()
)

if not class_dirs:
    raise RuntimeError("No class directories found!")

records = []
valid_images = {}
corrupt_files = []

print("\n========== EcoSort AI Dataset Analysis ==========\n")

# ==================================================
# 3. Scan and Validate Images
# ==================================================

for class_dir in class_dirs:

    class_name = class_dir.name
    valid_images[class_name] = []

    image_paths = [
        p for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"Scanning: {class_name}")

    for image_path in image_paths:

        try:
            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode
                img.verify()

            valid_images[class_name].append(image_path)

            records.append({
                "class": class_name,
                "filename": image_path.name,
                "width": width,
                "height": height,
                "mode": mode,
                "valid": True
            })

        except (OSError, ValueError, UnidentifiedImageError):
            corrupt_files.append(str(image_path))

            records.append({
                "class": class_name,
                "filename": image_path.name,
                "width": None,
                "height": None,
                "mode": None,
                "valid": False
            })

# ==================================================
# 4. Class Statistics
# ==================================================

df = pd.DataFrame(records)

summary = []

for class_name, paths in valid_images.items():

    total = sum(
        1 for p in class_dirs
        if p.name == class_name
    )

    image_count = len(paths)

    summary.append({
        "class": class_name,
        "images": image_count,
        "percentage": image_count / max(1, sum(
            len(v) for v in valid_images.values()
        )) * 100
    })

summary_df = pd.DataFrame(summary)

total_images = int(summary_df["images"].sum())

print("\n========== Class Distribution ==========\n")
print(summary_df.to_string(index=False))

print(f"\nTotal valid images: {total_images}")
print(f"Corrupt images: {len(corrupt_files)}")

if not summary_df.empty:
    largest = summary_df["images"].max()
    smallest = summary_df["images"].min()

    imbalance_ratio = largest / max(1, smallest)

    print(f"Class imbalance ratio: {imbalance_ratio:.2f}")

# ==================================================
# 5. Save CSV Reports
# ==================================================

summary_df.to_csv(
    REPORT_DIR / "class_distribution.csv",
    index=False
)

df.to_csv(
    REPORT_DIR / "image_metadata.csv",
    index=False
)

with open(
    REPORT_DIR / "corrupt_files.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(corrupt_files))

# ==================================================
# 6. Plot Class Distribution
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    summary_df["class"],
    summary_df["images"]
)

plt.title("TrashNet Dataset Class Distribution")
plt.xlabel("Waste Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "class_distribution.png",
    dpi=200
)

plt.close()

# ==================================================
# 7. Visualize Sample Images
# ==================================================

classes = list(valid_images.keys())

fig, axes = plt.subplots(
    len(classes),
    SAMPLES_PER_CLASS,
    figsize=(12, 15)
)

for row, class_name in enumerate(classes):

    samples = valid_images[class_name]

    selected = random.sample(
        samples,
        min(SAMPLES_PER_CLASS, len(samples))
    )

    for col in range(SAMPLES_PER_CLASS):

        ax = axes[row, col]

        ax.axis("off")

        if col < len(selected):

            with Image.open(selected[col]) as img:
                ax.imshow(img.convert("RGB"))

        if col == 0:
            ax.set_ylabel(
                class_name,
                fontsize=11
            )

plt.suptitle(
    "TrashNet Sample Images",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sample_images.png",
    dpi=180
)

plt.close()

# ==================================================
# 8. Final Summary
# ==================================================

print("\n========== Analysis Completed ==========\n")

print(f"Project: {PROJECT_ROOT}")
print(f"Dataset: {DATASET_DIR}")
print(f"Reports: {REPORT_DIR}")

print("\nGenerated files:")

for file in sorted(REPORT_DIR.iterdir()):
    print(f" - {file.name}")

