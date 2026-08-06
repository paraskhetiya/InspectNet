"""Training script for the defect classification model.

Usage:
    python src/models/train.py --epochs 50 --batch-size 16
    python src/models/train.py --model custom --epochs 80
"""

import os
import sys
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import tensorflow as tf
from src.data.loader import load_dataset, split_dataset
from src.data.preprocess import (
    resize_and_normalize, labels_to_onehot,
    build_augmentation_pipeline, save_processed_data,
)
from src.models.cnn import build_cnn, build_transfer_model
from src.evaluation.metrics import evaluate_model, plot_training_history


def parse_args():
    parser = argparse.ArgumentParser(description="Train defect classifier")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--model-out", type=str, default="models/defect_cnn.h5")
    parser.add_argument(
        "--model", type=str, default="transfer",
        choices=["transfer", "custom"],
        help="'transfer' (MobileNetV2) or 'custom' (CNN from scratch)",
    )
    return parser.parse_args()


def grayscale_to_rgb(images: np.ndarray) -> np.ndarray:
    """Repeat single-channel grayscale across 3 channels."""
    return np.repeat(images, 3, axis=-1)


def main():
    args = parse_args()

    print("=" * 60)
    print(f"  InspectNet Training | Model: {args.model.upper()}")
    print("=" * 60)

    # Load dataset
    print("\n[1/5] Loading dataset...")
    images, labels, class_names = load_dataset(args.data_dir)
    num_classes = len(class_names)

    # Preprocess
    print("\n[2/5] Preprocessing...")
    images = resize_and_normalize(images, target_size=(128, 128))
    splits = split_dataset(images, labels)

    X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
    y_train = labels_to_onehot(splits["y_train"], num_classes)
    y_val = labels_to_onehot(splits["y_val"], num_classes)
    y_test = labels_to_onehot(splits["y_test"], num_classes)

    save_processed_data(
        "data/processed",
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
    )

    # Build model
    print("\n[3/5] Building model...")
    if args.model == "transfer":
        X_train, X_val, X_test = map(grayscale_to_rgb, [X_train, X_val, X_test])
        model = build_transfer_model(
            input_shape=(128, 128, 3), num_classes=num_classes, dropout_rate=0.3,
        )
    else:
        model = build_cnn(
            input_shape=(128, 128, 1), num_classes=num_classes, light=True,
        )

    model.summary()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Train
    print("\n[4/5] Training...")
    augmentation = build_augmentation_pipeline()
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            args.model_out, monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train))
        .batch(args.batch_size)
        .map(lambda x, y: (augmentation(x, training=True), y))
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs, callbacks=callbacks,
    )

    # Evaluate
    print("\n[5/5] Evaluating on test set...")
    evaluate_model(model, X_test, y_test, class_names)
    plot_training_history(history, save_dir="models")
    print(f"\nModel saved to: {args.model_out}")


if __name__ == "__main__":
    main()
