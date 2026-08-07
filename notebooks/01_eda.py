"""EDA script for the NEU Surface Defect Database.

Run this before training to sanity-check the dataset:
  - class distribution (should be balanced: 300 per class)
  - sample images per class
  - near-duplicate detection across the dataset

Usage:
    python -m notebooks.01_eda --data-dir data/raw
"""

import os
import sys
import argparse
from collections import Counter, defaultdict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader import load_dataset_with_filenames, verify_dataset, dhash

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")


def plot_class_distribution(labels, class_names, save_dir):
    """Bar chart of how many images per class."""
    counts = Counter(labels)
    classes = [class_names[i] for i in sorted(counts.keys())]
    values = [counts[i] for i in sorted(counts.keys())]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(classes, values, color="#4A90D9", edgecolor="black", linewidth=0.5)

    # annotate bars
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(v), ha="center", va="bottom", fontsize=10)

    ax.set_title("Class Distribution — NEU Surface Defect Database", fontsize=13)
    ax.set_ylabel("Number of Images")
    ax.set_xlabel("Defect Type")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, "class_distribution.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"saved class distribution plot to {out}")


def plot_sample_grid(images, labels, class_names, save_dir, samples_per_class=3):
    """Grid showing a few example images per class."""
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, samples_per_class,
                             figsize=(3 * samples_per_class, 3 * n_classes))

    for cls_idx in range(n_classes):
        cls_mask = labels == cls_idx
        cls_images = images[cls_mask]

        # pick evenly spaced samples (not random, so it's reproducible)
        indices = np.linspace(0, len(cls_images) - 1,
                              samples_per_class, dtype=int)

        for j, img_idx in enumerate(indices):
            ax = axes[cls_idx, j] if n_classes > 1 else axes[j]
            ax.imshow(cls_images[img_idx], cmap="gray")
            ax.axis("off")
            if j == 0:
                ax.set_title(class_names[cls_idx], fontsize=10, fontweight="bold")

    plt.suptitle("Sample Images per Class", fontsize=14, y=1.01)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, "sample_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved sample grid to {out}")


def check_duplicates(images, labels, filenames, class_names):
    """Find near-duplicate images using perceptual hashing (dhash).

    This is the check that determines whether the "NEU crops overlap
    across samples" claim you see repeated everywhere is actually true
    for this copy of the data, instead of just assuming it and building
    a splitting strategy around a guess. Uses the same dhash() that
    src/data/loader.py uses for the real train/val/test split, so the
    numbers reported here match what the split actually did.
    """
    print("\nchecking for exact-hash duplicates (dhash)...")
    hashes = [dhash(img) for img in images]

    hash_map = defaultdict(list)
    for i, h in enumerate(hashes):
        hash_map[h].append(i)

    dupes_found = 0
    for h, indices in hash_map.items():
        if len(indices) > 1:
            dupes_found += len(indices) - 1
            if dupes_found <= 10:
                names = [filenames[i] for i in indices]
                print(f"  match: {names}")

    if dupes_found == 0:
        print("  no exact duplicates found")
    else:
        print(f"  found {dupes_found} exact-hash duplicate(s) total")

    print("\nchecking near-duplicates within each class (hamming distance <= 5)...")
    near_total = 0
    for cls_idx, cls_name in enumerate(class_names):
        idxs = np.where(labels == cls_idx)[0]
        cls_hashes = [hashes[i] for i in idxs]
        near = 0
        for a in range(len(cls_hashes)):
            for b in range(a + 1, len(cls_hashes)):
                if bin(cls_hashes[a] ^ cls_hashes[b]).count("1") <= 5:
                    near += 1
        near_total += near
        print(f"  {cls_name}: {near} near-duplicate pair(s)")

    if dupes_found == 0 and near_total == 0:
        print("\n  conclusion: this dataset does not have the near-duplicate "
              "problem some NEU writeups assume. a plain per-class random "
              "split would be fine here; the group-aware split in loader.py "
              "still runs but has ~no effect since there's nothing to group.")

    return dupes_found + near_total


def main():
    parser = argparse.ArgumentParser(description="EDA for NEU dataset")
    parser.add_argument("--data-dir", default="data/raw")
    args = parser.parse_args()

    print("=" * 50)
    print("  NEU Surface Defect Database — EDA")
    print("=" * 50)

    # verify dataset integrity
    print("\n--- dataset verification ---")
    verify_dataset(args.data_dir)

    # load everything
    print("\n--- loading images ---")
    images, labels, class_names, filenames = load_dataset_with_filenames(args.data_dir)

    # class distribution
    print("\n--- class distribution ---")
    for cls_idx, cls_name in enumerate(class_names):
        count = np.sum(labels == cls_idx)
        print(f"  {cls_name}: {count}")
    plot_class_distribution(labels, class_names, FIGURES_DIR)

    # sample grid
    print("\n--- sample images ---")
    plot_sample_grid(images, labels, class_names, FIGURES_DIR)

    # duplicate check
    print("\n--- duplicate check ---")
    check_duplicates(images, labels, filenames, class_names)

    print("\n--- done ---")
    print(f"all figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
