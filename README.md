# EcoSort AI

An Android app that tells you what material a piece of waste is made of, using the phone
camera (or a photo from the gallery). Everything runs **on the device**: no server, no
internet, no account.

It sorts a photo into six classes: **cardboard, glass, metal, paper, plastic, trash**,
and shows the confidence of each class. When the model is not sure, the app says so
instead of guessing.

## How it works

- **App:** Kotlin, Jetpack Compose, MVVM with `StateFlow`, CameraX for the camera.
- **Model:** MobileNetV2 (ImageNet pre-trained), fine-tuned on waste photos, exported to
  TFLite (float16, about 4.5 MB) and run with LiteRT. The input is a 224x224 RGB image with
  values 0-255; the normalisation is part of the model.
- **Flow:** camera or gallery image -> bitmap (rotation fixed) -> classifier on a background
  thread -> result screen with the probability of every class.
- **"Not sure" rule:** if the top class is under 50% or beats the second class by less than
  15 points, the app shows "Not sure" with its best guess.

## Results

Measured with `ml/src/finetune_trashbox.py` (held-out images, accuracy):

| Test set | Before TrashBox fine-tune | After |
|---|---|---|
| TrashNet test split (clean photos) | 85.5% | 86.1% |
| TrashBox hold-out (more varied photos) | 57.0% | 82.0% |

Small test sets, one run: treat these as rough numbers, not a benchmark.

## Limitations (please read)

- It is built for **one item, close up, on a plain background**. Busy scenes or several
  items in one photo are not recognised reliably, because the model gives one answer per
  photo. The "Not sure" message exists for those cases.
- Training photos are mostly clean web/product pictures. Real-world waste (crushed, dirty,
  piled up) is harder.
- There is no organic/food class and no electronics or medical class.
- An object detector (boxes around each item) was tried with YOLOv8 on a single-object
  dataset. It put one box around whole scenes, so it was removed from the app.
- The app was only tried by hand on one phone; there are no automated UI tests.

## Build and run

1. Open the `android/` folder in Android Studio.
2. Let Gradle sync, then press Run (a phone with USB debugging, or an emulator).
3. Grant the camera permission when asked. The gallery needs the photo permission.

Requirements: minSdk 26, targetSdk 37, AGP 9.4.1, Gradle 9.6.0.

## Training the model

The scripts are in `ml/src/` (Python, TensorFlow/Keras):

`data_exploration.py` -> `data_split.py` -> `train_mobilenetv2.py` -> `evaluate_models.py`
-> `export_litert.py` -> `validate_litert.py`, then optionally `finetune_trashbox.py`.

The datasets are **not** in this repository. Download them yourself and point the scripts
at them:

- TrashNet (Thung & Yang, Stanford), six classes.
- TrashBox (Kumsetty et al., FRUCT 2022): used for extra cardboard, glass, metal, paper and
  plastic photos. If you use it, cite the paper (see its repository). I did not find a
  license in the dataset repository, so no TrashBox images are included here.

## Project layout

```
android/   the app (Kotlin / Compose / CameraX / LiteRT)
ml/src/    training, evaluation and export scripts
ml/reports training curves, confusion matrices, comparison tables
```

## License

MIT, see [LICENSE](LICENSE). The datasets keep their own licenses.
