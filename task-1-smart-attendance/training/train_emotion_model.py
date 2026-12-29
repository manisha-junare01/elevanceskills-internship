"""
train_emotion_model.py
Trains and evaluates the emotion CNN on FER-2013 (48x48 grayscale).

Run from the project root:
    python -m training.train_emotion_model --quick     (tiny test run, ~minutes)
    python -m training.train_emotion_model             (real training)
    python -m training.train_emotion_model --epochs 15 (shorter real run)

Every number printed or saved comes from YOUR run on YOUR laptop.
The FER-2013 'test' folder is used only once, at the end. Early stopping
and learning-rate decisions use a validation split taken from 'train'.
"""

import argparse
import json
import logging
import os
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # before importing TF

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)

from config.settings import ensure_directories, load_settings, resolve_path  # noqa: E402
from utils.logger import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

IMAGE_SIZE = 48
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.1
SEED = 42
DEFAULT_EPOCHS = 30
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_datasets(root):
    """Return (train, validation, test, class_names)."""
    common = dict(
        labels="inferred", label_mode="int", color_mode="grayscale",
        image_size=(IMAGE_SIZE, IMAGE_SIZE), batch_size=BATCH_SIZE,
    )
    train = tf.keras.utils.image_dataset_from_directory(
        root / "train", validation_split=VALIDATION_SPLIT,
        subset="training", seed=SEED, **common)
    validation = tf.keras.utils.image_dataset_from_directory(
        root / "train", validation_split=VALIDATION_SPLIT,
        subset="validation", seed=SEED, **common)
    test = tf.keras.utils.image_dataset_from_directory(
        root / "test", shuffle=False, **common)
    return train, validation, test, train.class_names


def compute_class_weights(root, class_names):
    """
    Milder-than-balanced weights: sqrt(total / (n_classes * count)).
    Rare classes (disgust) count more, without destabilising training.
    """
    counts = []
    for name in class_names:
        folder = root / "train" / name
        counts.append(sum(1 for p in folder.iterdir()
                          if p.suffix.lower() in IMAGE_EXTENSIONS))
    total = sum(counts)
    weights = {i: float(np.sqrt(total / (len(counts) * c)))
               for i, c in enumerate(counts)}
    return weights, dict(zip(class_names, counts))


def build_model(num_classes):
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))
    x = layers.Rescaling(1.0 / 255)(inputs)

    # Augmentation: active only while training
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)

    # (filters, number of conv layers) per block
    for filters, repeats in ((32, 1), (64, 2), (128, 2)):
        for _ in range(repeats):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="emotion_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history, path):
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(history.history["accuracy"], label="train")
    left.plot(history.history["val_accuracy"], label="validation")
    left.set_title("Accuracy")
    left.set_xlabel("Epoch")
    left.legend()
    right.plot(history.history["loss"], label="train")
    right.plot(history.history["val_loss"], label="validation")
    right.set_title("Loss")
    right.set_xlabel("Epoch")
    right.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_confusion_matrix(y_true, y_pred, class_names, path):
    # labels=... forces all classes to appear, even if one never occurs
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=list(range(len(class_names))),
        display_labels=class_names, normalize="true",
        values_format=".2f", cmap="Blues", colorbar=False,
        xticks_rotation=45, ax=axis)
    axis.set_title("Emotion confusion matrix (rows sum to 1)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the emotion CNN.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="maximum epochs (early stopping may end sooner)")
    parser.add_argument("--quick", action="store_true",
                        help="tiny run on a small part of the data, only to "
                             "check that the pipeline works")
    args = parser.parse_args()

    setup_logging()
    tf.keras.utils.set_random_seed(SEED)
    settings = load_settings()
    ensure_directories(settings)
    root = resolve_path(settings, "emotion_dataset")
    reports_dir = resolve_path(settings, "reports_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_path(settings, "emotion_model")
    class_path = model_path.parent / "emotion_classes.json"

    if not (root / "train").is_dir() or not (root / "test").is_dir():
        print(f"ERROR: expected train/ and test/ folders in {root}")
        return 1

    train, validation, test, class_names = load_datasets(root)
    class_weights, class_counts = compute_class_weights(root, class_names)
    print("\nClasses:", class_names)
    print("Class weights:", {class_names[i]: round(w, 2)
                             for i, w in class_weights.items()})

    epochs = args.epochs
    if args.quick:
        train, validation = train.take(20), validation.take(5)
        # Every 7th test batch: the test folder is sorted by class, so this
        # samples ALL classes instead of only the first one.
        test = test.shard(num_shards=7, index=0)
        epochs = 2
        print("\nQUICK MODE: tiny subset. Results are meaningless; this only "
              "checks that everything runs. The model saved now will be "
              "replaced by the real training run.")

    train = train.cache().prefetch(tf.data.AUTOTUNE)
    validation = validation.cache().prefetch(tf.data.AUTOTUNE)
    test = test.cache().prefetch(tf.data.AUTOTUNE)

    model = build_model(len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    print(f"\nTraining for up to {epochs} epochs. Watch the time of the first "
          "epoch to estimate the total.\n")
    history = model.fit(train, validation_data=validation, epochs=epochs,
                        class_weight=class_weights, callbacks=callbacks)

    # ---------- evaluation on the untouched test set ----------
    print("\nEvaluating on the FER-2013 test set...")
    y_true = np.concatenate([labels.numpy() for _, labels in test])
    probabilities = model.predict(test, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    accuracy = accuracy_score(y_true, y_pred)
    text_report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0)
    print(f"\nTest images: {len(y_true)}   Accuracy: {accuracy * 100:.1f}%")
    print(text_report)

    # ---------- save everything ----------
    model.save(str(model_path))
    with open(class_path, "w", encoding="utf-8") as file:
        json.dump(class_names, file)
    save_training_curves(history, reports_dir / "emotion_training_curves.png")
    save_confusion_matrix(y_true, y_pred, class_names,
                          reports_dir / "emotion_confusion_matrix.png")

    best_epoch = int(np.argmax(history.history["val_accuracy"]))
    report = {
        "trained_on": datetime.now().isoformat(timespec="seconds"),
        "quick_mode": args.quick,
        "tensorflow_version": tf.__version__,
        "dataset": "FER-2013 (48x48 grayscale, 7 classes)",
        "train_images_per_class": class_counts,
        "validation_split": VALIDATION_SPLIT,
        "max_epochs": epochs,
        "epochs_run": len(history.history["loss"]),
        "best_epoch": best_epoch + 1,
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
        "test_images": int(len(y_true)),
        "test_accuracy": float(accuracy),
        "per_class": classification_report(
            y_true, y_pred, labels=list(range(len(class_names))),
            target_names=class_names, zero_division=0, output_dict=True),
        "notes": [
            "Test set used only for this final evaluation.",
            "FER-2013 labels are noisy; webcam faces differ from FER-2013 "
            "images, so live accuracy can be lower than test accuracy.",
        ],
    }
    with open(reports_dir / "emotion_model_report.json", "w",
              encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"\nModel saved:  {model_path}")
    print(f"Classes file: {class_path}")
    print(f"Reports saved in: {reports_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())