"""
Fine-tune the existing EcoSort MobileNetV2 model with extra TrashBox photos.

Run in Spyder (open this file -> press F5). It does NOT overwrite anything:
  - reads  : ml/models/mobilenetv2_final.keras  (your current model)
  - writes : ml/models/mobilenetv2_trashbox.keras
             ml/models/ecosort_float16_new.tflite   <- copy this to the app if it is better
             ml/reports/trashbox_comparison.csv

It keeps the same 6 classes (cardboard, glass, metal, paper, plastic, trash), the same
input (224x224x3, values 0-255, preprocessing inside the model) and the old TrashNet
data (so the 'trash' class is kept). TrashBox adds cardboard/glass/metal/paper/plastic
photos; its e-waste and medical folders are ignored.
"""
from pathlib import Path
import random

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight

# ------------------------------------------------------------------ settings
ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "ml" / "dataset" / "splits"
MODEL_DIR = ROOT / "ml" / "models"
REPORT_DIR = ROOT / "ml" / "reports"

TRASHBOX_DIR = Path(r"D:\TrashBox-main\TrashBox_train_dataset_subfolders")
PER_CLASS = 400            # TrashBox images used per class (lower = faster)
EPOCHS = 6
BATCH_SIZE = 16
LEARNING_RATE = 3e-5
UNFREEZE_LAST = 40         # backbone layers that may change
SEED = 42

# Put paths of your own test photos here (e.g. the pile of plastic bottles) to see
# what the OLD and the NEW model say about them:
MY_TEST_IMAGES = [
    # r"D:\EcoSortAI\test_photos\plastic_pile.jpg",
]

IMG_SIZE = (224, 224)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IDX = {c: i for i, c in enumerate(CLASSES)}
EXT = {".jpg", ".jpeg", ".png"}

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
print("TensorFlow:", tf.__version__)


# ------------------------------------------------------------------ data lists
def read_split(name):
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv")
    return [(str(ROOT / p), IDX[l]) for p, l in zip(df["filepath"], df["label"])]


old_train, old_val, old_test = read_split("train"), read_split("validation"), read_split("test")


def good_image(p):
    """Keep only images that TensorFlow itself can decode to 3 channels."""
    try:
        with Image.open(p) as im:
            im.verify()
        img = tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
        return img.shape.rank == 3 and img.shape[-1] == 3
    except Exception:
        return False


tb_train, tb_hold = [], []
print("\nScanning TrashBox (checks each image once, takes a minute)...")
for c in ["cardboard", "glass", "metal", "paper", "plastic"]:
    files = [f for f in (TRASHBOX_DIR / c).rglob("*") if f.suffix.lower() in EXT]
    random.shuffle(files)
    picked = []
    for f in files:
        if len(picked) >= PER_CLASS + 60:
            break
        if good_image(f):
            picked.append((str(f), IDX[c]))
    tb_train += picked[:PER_CLASS]
    tb_hold += picked[PER_CLASS:]
    print(f"  {c}: {len(picked[:PER_CLASS])} train, {len(picked[PER_CLASS:])} hold-out")

train_items = old_train + tb_train
val_items = old_val + tb_hold
print(f"\nTrain: {len(train_items)}  Validation: {len(val_items)}")


def make_ds(items, training=False):
    paths = [p for p, _ in items]
    labels = np.array([l for _, l in items], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(items), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.cast(tf.image.resize(img, IMG_SIZE), tf.float32)   # keep 0-255
        return img, label

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds, val_ds = make_ds(train_items, True), make_ds(val_items)
old_test_ds = make_ds(old_test)
tb_hold_ds = make_ds(tb_hold)

# ------------------------------------------------------------------ model
old_model = tf.keras.models.load_model(MODEL_DIR / "mobilenetv2_final.keras", compile=False)
model = tf.keras.models.load_model(MODEL_DIR / "mobilenetv2_final.keras", compile=False)

backbone = next(l for l in model.layers if "mobilenetv2" in l.name.lower())
backbone.trainable = True
for l in backbone.layers[:-UNFREEZE_LAST]:
    l.trainable = False
for l in backbone.layers:
    if isinstance(l, tf.keras.layers.BatchNormalization):
        l.trainable = False

y = np.array([l for _, l in train_items])
cw = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y)
class_weights = {i: float(w) for i, w in enumerate(cw)}
print("Class weights:", {CLASSES[i]: round(w, 2) for i, w in class_weights.items()})

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
    ],
)
model.save(MODEL_DIR / "mobilenetv2_trashbox.keras")

# ------------------------------------------------------------------ compare old vs new
old_model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
rows = []
for name, ds in [("TrashNet test (clean, old data)", old_test_ds), ("TrashBox hold-out (new data)", tb_hold_ds)]:
    _, a_old = old_model.evaluate(ds, verbose=0)
    _, a_new = model.evaluate(ds, verbose=0)
    rows.append({"set": name, "old_accuracy": round(a_old, 4), "new_accuracy": round(a_new, 4)})
cmp_df = pd.DataFrame(rows)
print("\n================ OLD vs NEW ================")
print(cmp_df.to_string(index=False))
cmp_df.to_csv(REPORT_DIR / "trashbox_comparison.csv", index=False)


def predict_one(m, path):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    p = m.predict(np.asarray(img, dtype=np.float32)[None], verbose=0)[0]
    top = np.argsort(-p)[:2]
    return ", ".join(f"{CLASSES[k]} {p[k]*100:.0f}%" for k in top)


for path in MY_TEST_IMAGES:
    print("\n", path)
    print("   old:", predict_one(old_model, path))
    print("   new:", predict_one(model, path))

# ------------------------------------------------------------------ export TFLite (float16)
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
out = MODEL_DIR / "ecosort_float16_new.tflite"
out.write_bytes(conv.convert())
print("\nSaved:", out)
print("If NEW is better, copy this file to the app as:")
print("  android/app/src/main/assets/ecosort_float16.tflite   (keep a backup of the old one!)")
