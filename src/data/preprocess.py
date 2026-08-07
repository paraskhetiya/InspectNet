"""Image preprocessing and augmentation for defect detection.

Two normalization paths:
  - MobileNetV2 transfer: preprocess_input maps to [-1, 1]
  - Custom CNN baseline: simple /255 to [0, 1]

The old code used /255 for everything, which is wrong for MobileNetV2 --
the pretrained weights expect [-1, 1] input range. Using [0, 1] doesn't
crash, it just silently degrades feature quality and the model ends up
relying on shallow patterns.
"""

import os

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenet_preprocess,
)


def resize_images(
    images: np.ndarray, target_size: tuple[int, int] = (128, 128)
) -> np.ndarray:
    """Resize grayscale images to target dimensions.

    Input: (N, H, W) uint8
    Output: (N, target_h, target_w, 1) float32, values still in [0, 255]
    """
    resized = []
    for img in images:
        r = tf.image.resize(
            img[..., np.newaxis], target_size, method="bilinear"
        )
        resized.append(r.numpy())
    return np.array(resized, dtype=np.float32)


def normalize_for_transfer(images: np.ndarray) -> np.ndarray:
    """Normalize images for MobileNetV2 (maps [0,255] -> [-1,1]).

    This is what the pretrained weights expect. Using /255 instead
    gives you [0,1] which technically works but the features are
    garbage compared to what you'd get with the right range.
    """
    # mobilenet_preprocess expects 3-channel input
    if images.shape[-1] == 1:
        images_rgb = np.repeat(images, 3, axis=-1)
    else:
        images_rgb = images
    return mobilenet_preprocess(images_rgb.copy())


def normalize_for_custom(images: np.ndarray) -> np.ndarray:
    """Simple [0,1] normalization for the from-scratch CNN baseline."""
    return images / 255.0


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Data augmentation that preserves defect semantics.

    Kept conservative -- defects are small and orientation matters.
    Added brightness/contrast jitter since the old pipeline only had
    flips and a tiny rotation which wasn't enough variety.
    """
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.05),
        layers.RandomBrightness(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


def labels_to_onehot(labels: np.ndarray, num_classes: int = 6) -> np.ndarray:
    """Integer labels -> one-hot vectors."""
    return tf.keras.utils.to_categorical(labels, num_classes=num_classes)


def save_processed_data(save_dir: str, **arrays) -> None:
    """Dump preprocessed arrays to disk so training is reproducible."""
    os.makedirs(save_dir, exist_ok=True)
    for name, arr in arrays.items():
        np.save(os.path.join(save_dir, f"{name}.npy"), arr)
    print(f"[preprocess] saved {len(arrays)} arrays to {save_dir}/")


def load_processed_data(save_dir: str, keys: list[str]) -> dict:
    """Load previously saved arrays."""
    data = {}
    for key in keys:
        path = os.path.join(save_dir, f"{key}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        data[key] = np.load(path)
    return data
