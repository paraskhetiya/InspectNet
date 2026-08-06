"""Image preprocessing and augmentation for defect detection."""

import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


def resize_and_normalize(
    images: np.ndarray, target_size: tuple[int, int] = (128, 128)
) -> np.ndarray:
    """Resize images and normalize pixel values to [0, 1].

    Args:
        images: Array of shape (N, H, W), dtype uint8.
        target_size: Target (height, width).

    Returns:
        Array of shape (N, target_h, target_w, 1), float32 in [0, 1].
    """
    resized = []
    for img in images:
        img_resized = tf.image.resize(
            img[..., np.newaxis], target_size, method="bilinear"
        )
        resized.append(img_resized.numpy())
    return np.array(resized, dtype=np.float32) / 255.0


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Build augmentation pipeline preserving defect semantics."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.05),
        ],
        name="data_augmentation",
    )


def labels_to_onehot(labels: np.ndarray, num_classes: int = 6) -> np.ndarray:
    """Convert integer labels to one-hot encoded vectors."""
    return tf.keras.utils.to_categorical(labels, num_classes=num_classes)


def save_processed_data(save_dir: str, **arrays) -> None:
    """Save preprocessed NumPy arrays to disk."""
    os.makedirs(save_dir, exist_ok=True)
    for name, arr in arrays.items():
        np.save(os.path.join(save_dir, f"{name}.npy"), arr)


def load_processed_data(save_dir: str, keys: list[str]) -> dict:
    """Load preprocessed NumPy arrays from disk."""
    data = {}
    for key in keys:
        filepath = os.path.join(save_dir, f"{key}.npy")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Processed data not found: {filepath}")
        data[key] = np.load(filepath)
    return data
