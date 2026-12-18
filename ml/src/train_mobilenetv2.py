from pathlib import Path
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight

# =====================================================
# 1. Configuration
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "ml" / "dataset" / "splits"
MODEL_DIR = ROOT / "ml" / "models"
REPORT_DIR = ROOT / "ml" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
HEAD_EPOCHS = 8
FINE_TUNE_EPOCHS = 5
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow:", tf.__version__)

# =====================================================
# 2. Load Data
# =====================================================

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")

class_names = sorted(train_df["label"].unique())
num_classes = len(class_names)

class_to_index = {
    name: i for i, name in enumerate(class_names)
}

with open(MODEL_DIR / "labels.json", "w") as f:
    json.dump(class_names, f, indent=4)

print("Classes:", class_names)

# =====================================================
# 3. Data Pipeline
# =====================================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)

    # Keep values in [0, 255].
    # MobileNetV2 preprocessing is applied inside the model.
    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(dataframe, training=False):

    paths = [
        str(ROOT / p)
        for p in dataframe["filepath"]
    ]

    labels = np.array([
        class_to_index[label]
        for label in dataframe["label"]
    ], dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)

# =====================================================
# 4. Class Weights
# =====================================================

y_train = np.array([
    class_to_index[label]
    for label in train_df["label"]
])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=y_train
)

class_weights = {
    i: float(w)
    for i, w in enumerate(weights)
}

# =====================================================
# 5. Data Augmentation
# =====================================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
], name="augmentation")

# =====================================================
# 6. MobileNetV2 Backbone
# =====================================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(
    shape=(224, 224, 3),
    name="image"
)

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
    name="predictions"
)(x)

model = tf.keras.Model(
    inputs,
    outputs,
    name="EcoSort_MobileNetV2"
)

# =====================================================
# 7. Phase One: Train Classification Head
# =====================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_head = [

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "mobilenet_head_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )
]

print("\n========== Phase 1: Frozen Backbone ==========\n")

history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_head,
    verbose=1
)

# =====================================================
# 8. Phase Two: Fine Tuning
# =====================================================

base_model.trainable = True

# Freeze all but the last 30 layers.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_fine = [

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "mobilenet_finetuned_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7
    )
]

print("\n========== Phase 2: Fine Tuning ==========\n")

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    initial_epoch=len(history_head.epoch),
    epochs=len(history_head.epoch) + FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_fine,
    verbose=1
)

# =====================================================
# 9. Save Final Model
# =====================================================

model.save(MODEL_DIR / "mobilenetv2_final.keras")

history = {}

for key in history_head.history:
    history[key] = (
        history_head.history[key]
        + history_fine.history[key]
    )

history_df = pd.DataFrame(history)

history_df.to_csv(
    REPORT_DIR / "mobilenetv2_history.csv",
    index=False
)

# =====================================================
# 10. Plot Training Curves
# =====================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(history_df["accuracy"], label="Train")
axes[0].plot(history_df["val_accuracy"], label="Validation")
axes[0].axvline(
    len(history_head.epoch) - 0.5,
    linestyle="--",
    label="Fine-tuning"
)
axes[0].set_title("MobileNetV2 Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(history_df["loss"], label="Train")
axes[1].plot(history_df["val_loss"], label="Validation")
axes[1].axvline(
    len(history_head.epoch) - 0.5,
    linestyle="--",
    label="Fine-tuning"
)
axes[1].set_title("MobileNetV2 Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "mobilenetv2_training.png",
    dpi=200
)

plt.close()

# =====================================================
# 11. Final Validation
# =====================================================

val_loss, val_accuracy = model.evaluate(
    val_ds,
    verbose=1
)

print("\n========== MobileNetV2 Completed ==========")
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Validation Loss: {val_loss:.4f}")

print("\nSaved model:")
print(MODEL_DIR / "mobilenetv2_final.keras")

