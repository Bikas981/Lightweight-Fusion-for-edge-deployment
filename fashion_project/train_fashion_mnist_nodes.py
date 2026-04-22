"""Train two compact Fashion-MNIST nodes and export tiny TFLite models.

Node A: clean training (no augmentation in the model graph).
Node B: augmentation-trained (random rotation/translation/noise in the graph).

Outputs:
- flutter_app/assets/models/model_a.tflite
- flutter_app/assets/models/model_b.tflite
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import tensorflow as tf


SEED = 2026
NUM_CLASSES = 10


def set_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)


def load_fashion_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return x_train, y_train, x_test, y_test


def build_node_a() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(28, 28, 1), name="image")
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(24, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="probabilities")(x)
    return tf.keras.Model(inputs, outputs, name="fashion_node_a")


def build_node_b() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(28, 28, 1), name="image")

    # Keep augmentation in graph so train-time behavior differs from Node A.
    x = tf.keras.layers.RandomRotation(0.05)(inputs)
    x = tf.keras.layers.RandomTranslation(height_factor=0.04, width_factor=0.04)(x)
    x = tf.keras.layers.GaussianNoise(0.04)(x)

    x = tf.keras.layers.SeparableConv2D(12, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.SeparableConv2D(24, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="probabilities")(x)
    return tf.keras.Model(inputs, outputs, name="fashion_node_b")


def train_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    batch_size: int,
) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks: Iterable[tf.keras.callbacks.Callback] = (
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max", factor=0.5, patience=1),
    )

    model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=list(callbacks),
        verbose=2,
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[{model.name}] test loss={loss:.4f} | test acc={acc:.4f}")
    return model


def export_tflite_float16(model: tf.keras.Model, out_path: Path) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_bytes = converter.convert()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)

    size_kb = len(tflite_bytes) / 1024.0
    print(f"Saved {out_path} ({size_kb:.1f} KB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Node A/Node B on Fashion-MNIST and export TFLite models.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path("flutter_app") / "assets" / "models"),
        help="Directory where model_a.tflite and model_b.tflite are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_determinism(SEED)

    x_train, y_train, x_test, y_test = load_fashion_mnist()

    node_a = build_node_a()
    node_b = build_node_b()

    print("Training Node A (clean)...")
    node_a = train_model(node_a, x_train, y_train, x_test, y_test, args.epochs, args.batch_size)

    print("Training Node B (augmentation-trained)...")
    node_b = train_model(node_b, x_train, y_train, x_test, y_test, args.epochs, args.batch_size)

    out_dir = Path(args.out_dir)
    export_tflite_float16(node_a, out_dir / "model_a.tflite")
    export_tflite_float16(node_b, out_dir / "model_b.tflite")

    print("Done. Copying is not required when using the default --out-dir.")


if __name__ == "__main__":
    main()
