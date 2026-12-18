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
EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow:", tf.__version__)
print("Devices:", tf.config.list_physical_devices())

# =====================================================
# 2. Load CSV Files
# =====================================================

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
val_df = pd.read_csv(SPLIT_DIR / "validation.csv")

class_names = sorted(train_df["label"].unique())
num_classes = len(class_names)

class_to_index = {
    name: index
    for index, name in enumerate(class_names)
}

print("\nClasses:", class_names)
print("Number of classes:", num_classes)

with open(MODEL_DIR / "labels.json", "w") as f:
    json.dump(class_names, f, indent=4)

# =====================================================
# 3. Dataset Pipeline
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

    image = tf.cast(image, tf.float32) / 255.0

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

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df, training=False)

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
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nClass weights:")
for name, index in class_to_index.items():
    print(name, ":", round(class_weights[index], 3))

# =====================================================
# 5. Data Augmentation
# =====================================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10),
], name="data_augmentation")

# =====================================================
# 6. Custom CNN Architecture
# =====================================================

inputs = tf.keras.Input(
    shape=(224, 224, 3),
    name="image"
)

x = augmentation(inputs)

for filters in [32, 64, 128, 256]:

    x = tf.keras.layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2
    )(x)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
    name="predictions"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="EcoSort_Custom_CNN"
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n========== Model Summary ==========")
model.summary()

# =====================================================
# 7. Callbacks
# =====================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "custom_cnn_best.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

# =====================================================
# 8. Training
# =====================================================

print("\n========== Training Started ==========\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# =====================================================
# 9. Save Final Model
# =====================================================

model.save(MODEL_DIR / "custom_cnn_final.keras")

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    REPORT_DIR / "custom_cnn_history.csv",
    index=False
)

# =====================================================
# 10. Training Curves
# =====================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(history_df["accuracy"], label="Train")
axes[0].plot(history_df["val_accuracy"], label="Validation")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(history_df["loss"], label="Train")
axes[1].plot(history_df["val_loss"], label="Validation")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "custom_cnn_training.png",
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

print("\n========== Training Completed ==========")
print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f}")

print("\nSaved model:")
print(MODEL_DIR / "custom_cnn_final.keras")

print("\nTraining report:")
print(REPORT_DIR / "custom_cnn_training.png")

