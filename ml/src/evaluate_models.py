from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "ml" / "dataset" / "splits"
MODEL_DIR = ROOT / "ml" / "models"
REPORT_DIR = ROOT / "ml" / "reports"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

class_names = sorted(
    pd.read_csv(SPLIT_DIR / "train.csv")["label"].unique()
)

test_df = pd.read_csv(SPLIT_DIR / "validation.csv")

print("Evaluation set:", len(test_df))
print("Classes:", class_names)


# -----------------------------------------------------
# Load images
# -----------------------------------------------------

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    image = tf.cast(image, tf.float32)

    return image, label


paths = [
    str(ROOT / p)
    for p in test_df["filepath"]
]

label_to_index = {
    name: i for i, name in enumerate(class_names)
}

y_true = np.array([
    label_to_index[name]
    for name in test_df["label"]
])

dataset = tf.data.Dataset.from_tensor_slices(
    (paths, y_true)
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

# -----------------------------------------------------
# Evaluation function
# -----------------------------------------------------

def evaluate_model(model_name, model_path, scale_input):

    print("\n" + "=" * 55)
    print("MODEL:", model_name)
    print("=" * 55)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    y_pred_probs = []

    for images, _ in dataset:

        if scale_input:
            images = images / 255.0

        predictions = model(
            images,
            training=False
        )

        y_pred_probs.extend(predictions.numpy())

    y_pred_probs = np.array(y_pred_probs)

    y_pred = np.argmax(y_pred_probs, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Save classification report
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        REPORT_DIR / f"{model_name}_classification_report.csv"
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(8, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{model_name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # Model size
    model_size_mb = Path(model_path).stat().st_size / (1024 ** 2)

    # Warm-up and inference timing
    sample = tf.zeros((1, 224, 224, 3), dtype=tf.float32)

    if scale_input:
        sample = sample / 255.0

    for _ in range(5):
        model(sample, training=False)

    start = time.perf_counter()

    repetitions = 30

    for _ in range(repetitions):
        model(sample, training=False)

    elapsed = time.perf_counter() - start

    latency_ms = elapsed / repetitions * 1000

    print(f"\nModel size: {model_size_mb:.2f} MB")
    print(f"CPU inference latency: {latency_ms:.2f} ms/image")

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "model_size_mb": model_size_mb,
        "latency_ms": latency_ms
    }


# -----------------------------------------------------
# Evaluate both models
# -----------------------------------------------------

results = []

results.append(
    evaluate_model(
        "custom_cnn",
        MODEL_DIR / "custom_cnn_final.keras",
        scale_input=True
    )
)

results.append(
    evaluate_model(
        "mobilenetv2",
        MODEL_DIR / "mobilenetv2_final.keras",
        scale_input=False
    )
)

# -----------------------------------------------------
# Save comparison
# -----------------------------------------------------

comparison = pd.DataFrame(results)

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nEvaluation completed successfully!")

