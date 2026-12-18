from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "ml" / "models"
SPLIT_DIR = ROOT / "ml" / "dataset" / "splits"
REPORT_DIR = ROOT / "ml" / "reports"

IMG_SIZE = (224, 224)

# -----------------------------------------------------
# Load models and data
# -----------------------------------------------------

keras_model = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv2_final.keras",
    compile=False
)

float32_interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_DIR / "ecosort_float32.tflite")
)

float16_interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_DIR / "ecosort_float16.tflite")
)

float32_interpreter.allocate_tensors()
float16_interpreter.allocate_tensors()

interpreters = {
    "Float32": float32_interpreter,
    "Float16": float16_interpreter
}

details = {}

for name, interpreter in interpreters.items():
    details[name] = {
        "input": interpreter.get_input_details()[0],
        "output": interpreter.get_output_details()[0]
    }

df = pd.read_csv(SPLIT_DIR / "validation.csv")

class_names = sorted(
    pd.read_csv(SPLIT_DIR / "train.csv")["label"].unique()
)

class_to_index = {
    name: i for i, name in enumerate(class_names)
}

y_true = np.array([
    class_to_index[label] for label in df["label"]
])

# -----------------------------------------------------
# Load all validation images
# -----------------------------------------------------

images = []

for relative_path in df["filepath"]:

    path = ROOT / relative_path

    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize(IMG_SIZE)

        array = np.asarray(
            img,
            dtype=np.float32
        )

    images.append(array)

images = np.asarray(images, dtype=np.float32)

print("Validation images:", len(images))
print("Image shape:", images.shape)

# -----------------------------------------------------
# Keras predictions
# -----------------------------------------------------

print("\nEvaluating Keras...")

keras_start = time.perf_counter()

keras_probs = keras_model.predict(
    images,
    batch_size=16,
    verbose=0
)

keras_time = (
    time.perf_counter() - keras_start
) / len(images) * 1000

keras_pred = np.argmax(keras_probs, axis=1)

# -----------------------------------------------------
# LiteRT predictions
# -----------------------------------------------------

results = []

for name, interpreter in interpreters.items():

    print(f"\nEvaluating {name}...")

    input_info = details[name]["input"]
    output_info = details[name]["output"]

    input_index = input_info["index"]
    output_index = output_info["index"]

    predictions = []

    start = time.perf_counter()

    for image in images:

        batch = np.expand_dims(image, axis=0)

        interpreter.set_tensor(
            input_index,
            batch.astype(input_info["dtype"])
        )

        interpreter.invoke()

        output = interpreter.get_tensor(output_index)

        predictions.append(output[0])

    elapsed = time.perf_counter() - start

    predictions = np.asarray(predictions)

    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    max_difference = np.max(
        np.abs(keras_probs - predictions)
    )

    mean_difference = np.mean(
        np.abs(keras_probs - predictions)
    )

    latency = elapsed / len(images) * 1000

    size = (
        MODEL_DIR / f"ecosort_{name.lower()}.tflite"
    ).stat().st_size / (1024 ** 2)

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "size_mb": size,
        "latency_ms": latency,
        "max_abs_difference": max_difference,
        "mean_abs_difference": mean_difference
    })

# -----------------------------------------------------
# Keras reference
# -----------------------------------------------------

keras_accuracy = accuracy_score(y_true, keras_pred)

keras_f1 = f1_score(
    y_true,
    keras_pred,
    average="macro",
    zero_division=0
)

results.append({
    "model": "Keras",
    "accuracy": keras_accuracy,
    "macro_f1": keras_f1,
    "size_mb": (
        MODEL_DIR / "mobilenetv2_final.keras"
    ).stat().st_size / (1024 ** 2),
    "latency_ms": keras_time,
    "max_abs_difference": 0.0,
    "mean_abs_difference": 0.0
})

# -----------------------------------------------------
# Save results
# -----------------------------------------------------

report = pd.DataFrame(results)

report.to_csv(
    REPORT_DIR / "litert_validation_report.csv",
    index=False
)

print("\n========== FULL VALIDATION RESULTS ==========")
print(report.to_string(index=False))

print("\nSaved:")
print(REPORT_DIR / "litert_validation_report.csv")

