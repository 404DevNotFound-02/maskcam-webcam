"""
train.py
Trains the Keras CNN on the Karan-Malik face mask dataset and saves mymodel.h5.

Dataset structure expected (same as Karan-Malik/FaceMaskDetector repo):
    train/
        with_mask/      ← images of people wearing masks
        without_mask/   ← images of people without masks
    test/
        with_mask/
        without_mask/

Usage:
    python train.py
    python train.py --train_dir train --test_dir test --epochs 10
"""

import argparse
import os

# Suppress TensorFlow info logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

OUTPUT_MODEL = "mymodel.h5"
IMG_SIZE     = (150, 150)
BATCH_SIZE   = 16


def build_model():
    """Exact CNN architecture from the Karan-Malik repo."""
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(150, 150, 3)),
        MaxPooling2D(),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(),
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(),
        Flatten(),
        Dense(100, activation="relu"),
        Dense(1, activation="sigmoid"),   # 0 = Mask, 1 = No Mask
    ])
    model.compile(optimizer=Adam(), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser(description="Train face mask CNN")
    ap.add_argument("--train_dir", default="train",  help="Training data folder")
    ap.add_argument("--test_dir",  default="test",   help="Test data folder")
    ap.add_argument("--epochs",    type=int, default=10)
    args = ap.parse_args()

    for d in [args.train_dir, args.test_dir]:
        if not os.path.isdir(d):
            print(f"[ERROR] Directory '{d}' not found.\n"
                  "        Clone the dataset from:\n"
                  "        https://github.com/Karan-Malik/FaceMaskDetector\n"
                  "        and place the 'train/' and 'test/' folders here.")
            return

    # ── Data generators ──────────────────────────────────────────────────────
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    test_gen = ImageDataGenerator(rescale=1.0 / 255)

    training_set = train_gen.flow_from_directory(
        args.train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
    )
    test_set = test_gen.flow_from_directory(
        args.test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
    )

    print(f"\n[INFO] Class mapping: {training_set.class_indices}")
    print(f"[INFO] Training on {training_set.samples} images, "
          f"validating on {test_set.samples} images\n")

    # ── Train ────────────────────────────────────────────────────────────────
    model = build_model()
    model.summary()

    model.fit(
        training_set,
        epochs=args.epochs,
        validation_data=test_set,
    )

    # ── Save ─────────────────────────────────────────────────────────────────
    model.save(OUTPUT_MODEL)
    print(f"\n[INFO] Model saved to '{OUTPUT_MODEL}'")
    print("[INFO] Now run:  python main.py")


if __name__ == "__main__":
    main()
