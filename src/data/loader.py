"""Dataset loading utilities for the NEU Surface Defect Database."""

import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

CLASS_NAMES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted_Surface",
    "Rolled-in_Scale",
    "Scratches",
]


def load_dataset(data_dir: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load images from class-named subdirectories as grayscale arrays.

    Args:
        data_dir: Root folder containing one subdirectory per class.

    Returns:
        Tuple of (images, labels, class_names).
    """
    images, labels = [], []

    class_names = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    if not class_names:
        raise FileNotFoundError(
            f"No class subdirectories found in '{data_dir}'."
        )

    print(f"Found {len(class_names)} classes: {class_names}")

    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        image_files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith((".bmp", ".jpg", ".jpeg", ".png"))
        ]
        print(f"  {class_name}: {len(image_files)} images")

        for img_file in image_files:
            img = cv2.imread(
                os.path.join(class_dir, img_file), cv2.IMREAD_GRAYSCALE
            )
            if img is None:
                continue
            images.append(img)
            labels.append(class_idx)

    images, labels = np.array(images), np.array(labels)
    print(f"Total: {len(images)} images across {len(class_names)} classes")
    return images, labels, class_names


def split_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict:
    """Stratified train/val/test split.

    Returns:
        Dict with keys X_train, X_val, X_test, y_train, y_val, y_test.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    X_temp, X_test, y_temp, y_test = train_test_split(
        images, labels,
        test_size=test_ratio,
        stratify=labels,
        random_state=random_state,
    )

    relative_val = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val,
        stratify=y_temp,
        random_state=random_state,
    )

    print(f"Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
    }
