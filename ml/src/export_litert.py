from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "ml" / "models"
SPLIT_DIR = ROOT / "ml" / "dataset" / "splits"
REPORT_DIR = ROOT / "ml" / "reports"

MODEL_DIR.mkdir(exist_ok=True, parents=True)
REPORT_DIR.mkdir(exist_ok=True, parents=True)

KERAS_PATH = MODEL_DIR / "mobilenetv2_final.keras"

FLOAT32_PATH = MODEL_DIR / "ecosort_float32.tflite"
FLOAT16_PATH = MODEL_DIR / "ecosort_float16.tflite"

IMG_SIZE = (224, 224)

print("Loading Keras model...")

model = tf.keras.models.load_model(
    KERAS_PATH,
    compile=False
)

# -----------------------------------------------------
# 1. Convert Float32
# -----------------------------------------------------

print("\nConverting Float32 model...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

float32_model = converter.convert()

FLOAT32_PATH.write_bytes(float32_model)

print("Float32 conversion completed.")

# -----------------------------------------------------
# 2. Convert Float16
# -----------------------------------------------------

print("\nConverting Float16 model...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [
    tf.lite.Optimize.DEFAULT
]

converter.target_spec.supported_types = [
    tf.float16
]

float16_model = converter.convert()

FLOAT16_PATH.write_bytes(float16_model)

print("Float16 conversion completed.")

# -----------------------------------------------------
# 3. Load Validation Sample
# -----------------------------------------------------

val_df = pd.read_csv(
    SPLIT_DIR / "validation.csv"
)

sample_path = ROOT / val_df.iloc[0]["filepath"]

image = Image.open(sample_path).convert("RGB")
image = image.resize(IMG_SIZE)

image_array = np.asarray(
    image,
    dtype=np.float32
)

image_array = np.expand_dims(image_array, axis=0)

# -----------------------------------------------------
# 4. Keras Prediction
# -----------------------------------------------------

keras_prediction = model(
    image_array,
    training=False
).numpy()

# -----------------------------------------------------
# 5. LiteRT Verification
# -----------------------------------------------------

def verify_model(model_path):

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path)
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_index = input_details[0]["index"]
    output_index = output_details[0]["index"]

    expected_shape = input_details[0]["shape"]

    print("\nChecking:", model_path.name)
    print("Input shape:", expected_shape)
    print("Input dtype:", input_details[0]["dtype"])

    interpreter.set_tensor(
        input_index,
        image_array.astype(input_details[0]["dtype"])
    )

    interpreter.invoke()

    prediction = interpreter.get_tensor(
        output_index
    )

    difference = np.max(
        np.abs(keras_prediction - prediction)
    )

    predicted_class = np.argmax(prediction[0])

    print("Predicted class index:", predicted_class)
    print("Max absolute difference:", difference)

    return {
        "model": model_path.name,
        "size_mb": model_path.stat().st_size / (1024 ** 2),
        "max_abs_difference": float(difference)
    }


results = []

results.append(verify_model(FLOAT32_PATH))
results.append(verify_model(FLOAT16_PATH))

# -----------------------------------------------------
# 6. Save Report
# -----------------------------------------------------

report = pd.DataFrame(results)

report.to_csv(
    REPORT_DIR / "litert_conversion_report.csv",
    index=False
)

print("\n========== Conversion Summary ==========")

print(report.to_string(index=False))

print("\nConversion completed successfully!")

