"""Dataset loading and splitting for the NEU Surface Defect Database.

NEU ships in two different layouts depending on where you get it from,
and this bit me: the "classification" release (NEU-CLS) hands you one
folder per class, but the more commonly-downloaded "detection" release
(NEU-DET) hands you a single flat IMAGES/ folder plus a matching
ANNOTATIONS/ folder of Pascal-VOC xml files, with the class baked into
the filename instead (crazing_1.jpg, inclusion_1.jpg, ...).

I originally wrote this loader assuming NEU-CLS (one dir per class).
Pointed at a NEU-DET folder, os.listdir(data_dir) only sees two
directories — "ANNOTATIONS" and "IMAGES" — and happily treats those
as the two "classes". Every image lands in the IMAGES bucket, so the
model is trained on a single label the whole time. That's the actual
source of the 100% accuracy: it's not memorization, the target is
constant, there is nothing to get wrong. Below handles both layouts.

Second thing I checked, because every NEU writeup online repeats the
claim that these are overlapping crops from a handful of source steel
strips: whether a random split would actually leak near-duplicates
across train/test. Ran a perceptual-hash (dhash) pass over all 1800
images, first with exact-hash matching (found one duplicate pair,
looked clean) and then properly with hamming-distance clustering,
which is what notebooks/01_eda.py reports. Turns out it's real, just
not evenly spread: Inclusion, Patches, Pitted_Surface and Scratches
each have a handful of near-duplicate clusters, Crazing and
Rolled-in_Scale have none. So the grouping in find_duplicate_groups()
below is driven by that measured hamming-distance clustering, not a
"group every N filenames" guess — it groups whatever dhash actually
finds, per class, whatever that turns out to be.
"""

import os
import re
from collections import defaultdict

import cv2
import numpy as np

CLASS_NAMES = [
    "Crazing",
    "Inclusion",
    "Patches",
    "Pitted_Surface",
    "Rolled-in_Scale",
    "Scratches",
]

# lowercase filename prefix (NEU-DET) -> canonical class name
_PREFIX_TO_CLASS = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted_Surface",
    "rolled-in_scale": "Rolled-in_Scale",
    "scratches": "Scratches",
}

# NEU has 300 images per class, 1800 total
EXPECTED_PER_CLASS = 300
EXPECTED_TOTAL = 1800

IMG_EXTS = (".bmp", ".jpg", ".jpeg", ".png")


def _is_neu_det_layout(data_dir: str) -> bool:
    """NEU-DET has a flat IMAGES/ folder instead of per-class dirs."""
    return os.path.isdir(os.path.join(data_dir, "IMAGES"))


def _label_from_filename(fname: str) -> str | None:
    """'crazing_142.jpg' -> 'Crazing'. Returns None if we don't recognize it."""
    stem = os.path.splitext(fname)[0]
    prefix = re.sub(r"_\d+$", "", stem).lower()
    return _PREFIX_TO_CLASS.get(prefix)


def _list_images_flat(data_dir: str) -> list[str]:
    images_dir = os.path.join(data_dir, "IMAGES")
    return sorted(
        f for f in os.listdir(images_dir) if f.lower().endswith(IMG_EXTS)
    )


def load_dataset(data_dir: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load all images as grayscale, figuring out the layout automatically.

    Returns (images, labels, class_names). Images are raw uint8,
    no normalization yet — that happens in preprocess.py.
    """
    images, labels, class_names, _ = load_dataset_with_filenames(data_dir)
    return images, labels, class_names


def verify_dataset(data_dir: str, class_names: list[str] = None) -> bool:
    """Quick sanity check — make sure we have 300 images per class.

    Returns True if everything looks right, prints warnings otherwise.
    """
    class_names = class_names or CLASS_NAMES
    counts = defaultdict(int)

    if _is_neu_det_layout(data_dir):
        for fname in _list_images_flat(data_dir):
            cls = _label_from_filename(fname)
            if cls is not None:
                counts[cls] += 1
    else:
        for cls in class_names:
            cls_dir = os.path.join(data_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            counts[cls] = len([
                f for f in os.listdir(cls_dir) if f.lower().endswith(IMG_EXTS)
            ])

    ok = True
    total = 0
    for cls in class_names:
        count = counts.get(cls, 0)
        total += count
        if count != EXPECTED_PER_CLASS:
            print(f"  ⚠ {cls}: expected {EXPECTED_PER_CLASS}, got {count}")
            ok = False

    if total != EXPECTED_TOTAL:
        print(f"  ⚠ total: expected {EXPECTED_TOTAL}, got {total}")
        ok = False
    else:
        print(f"[verify] dataset looks good: {total} images, {len(class_names)} classes")

    return ok


def dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash — resize small, compare adjacent pixels, pack into an int.

    Two images with the same dhash look near-identical to the eye.
    Used both for the EDA duplicate report and for the split below.
    """
    resized = cv2.resize(image, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return sum(2 ** i for i, v in enumerate(diff.flatten()) if v)


def find_duplicate_groups(images: np.ndarray, hamming_threshold: int = 5) -> np.ndarray:
    """Assign each image a group id based on near-duplicate clusters.

    First pass at this only checked for exact dhash matches, which
    found a single duplicate pair and made the whole dataset look
    clean. Running the EDA notebook's hamming-distance check (<=5, same
    threshold used there) turned up real near-duplicate clusters in
    Inclusion, Patches, Pitted_Surface and Scratches — just not in
    Crazing or Rolled-in_Scale. So this does actual union-find over
    pairwise hamming distance instead of exact equality: two images
    within `hamming_threshold` bits of each other end up in the same
    group (and transitively, chains of near-duplicates too), everything
    else gets its own singleton group.

    O(n^2) hash comparisons — fine at NEU's size (1800 images, ~3.2M
    comparisons, a couple seconds), would need a proper LSH index to
    scale past a few tens of thousands of images.
    """
    n = len(images)
    hashes = [dhash(img) for img in images]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if bin(hashes[i] ^ hashes[j]).count("1") <= hamming_threshold:
                union(i, j)

    groups = np.empty(n, dtype=np.int64)
    remap: dict[int, int] = {}
    for i in range(n):
        root = find(i)
        if root not in remap:
            remap[root] = len(remap)
        groups[i] = remap[root]
    return groups


def split_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    filenames: list[str] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict:
    """Group-aware stratified split.

    Groups are near-duplicate clusters found by hamming-distance
    clustering on dhash (see find_duplicate_groups), not a guess about
    filename structure. On the current NEU-DET copy that's a real
    effect in 4 of the 6 classes (Inclusion, Patches, Pitted_Surface,
    Scratches) — see notebooks/01_eda.py output for exact counts.
    Crazing and Rolled-in_Scale have no near-duplicates, so those two
    classes split essentially at random.

    `filenames` is accepted for backwards compatibility / logging but
    no longer drives the grouping.

    Returns dict with X_train, X_val, X_test, y_train, y_val, y_test.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "ratios must sum to 1.0"

    rng = np.random.RandomState(random_state)

    # figure out which group each image belongs to (near-duplicate clusters)
    groups = find_duplicate_groups(images)
    _, group_sizes = np.unique(groups, return_counts=True)
    dupe_clusters = int(np.sum(group_sizes > 1))
    if dupe_clusters:
        print(f"[split] found {dupe_clusters} near-duplicate cluster(s) "
              f"({int(np.sum(group_sizes[group_sizes > 1]))} images) — "
              f"keeping each cluster in a single split")
    else:
        print("[split] no near-duplicate images found — grouping has no effect, "
              "this is effectively a per-class random split")

    # for each class, split groups (not images) into train/val/test
    train_mask = np.zeros(len(images), dtype=bool)
    val_mask = np.zeros(len(images), dtype=bool)
    test_mask = np.zeros(len(images), dtype=bool)

    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        cls_indices = np.where(labels == lbl)[0]
        cls_groups = groups[cls_indices]

        # get unique groups for this class and shuffle them
        unique_groups = np.unique(cls_groups)
        rng.shuffle(unique_groups)

        n_groups = len(unique_groups)
        n_test = max(1, int(n_groups * test_ratio))
        n_val = max(1, int(n_groups * val_ratio))
        # everything else goes to train

        test_groups = set(unique_groups[:n_test])
        val_groups = set(unique_groups[n_test:n_test + n_val])
        train_groups = set(unique_groups[n_test + n_val:])

        for i in cls_indices:
            g = groups[i]
            if g in test_groups:
                test_mask[i] = True
            elif g in val_groups:
                val_mask[i] = True
            else:
                train_mask[i] = True

    X_train, y_train = images[train_mask], labels[train_mask]
    X_val, y_val = images[val_mask], labels[val_mask]
    X_test, y_test = images[test_mask], labels[test_mask]

    print(f"[split] train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # sanity: make sure nothing fell through
    total = len(X_train) + len(X_val) + len(X_test)
    if total != len(images):
        print(f"  ⚠ split accounting mismatch: {total} vs {len(images)}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
    }


def load_dataset_with_filenames(data_dir: str):
    """Same as load_dataset but also returns the list of filenames.

    We need filenames to extract group IDs for the split. Handles
    both NEU-DET (flat IMAGES/ folder, class in filename) and NEU-CLS
    (one folder per class) layouts — see the module docstring for why.
    """
    if _is_neu_det_layout(data_dir):
        return _load_neu_det(data_dir)
    return _load_neu_cls(data_dir)


def _load_neu_det(data_dir: str):
    """Flat IMAGES/ folder, e.g. 'data/raw/IMAGES/crazing_142.jpg'."""
    images, labels, filenames = [], [], []
    images_dir = os.path.join(data_dir, "IMAGES")

    skipped = 0
    for fname in _list_images_flat(data_dir):
        cls = _label_from_filename(fname)
        if cls is None:
            skipped += 1
            continue
        img = cv2.imread(os.path.join(images_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            skipped += 1
            continue
        images.append(img)
        labels.append(CLASS_NAMES.index(cls))
        filenames.append(fname)

    if skipped:
        print(f"[loader] skipped {skipped} files (unreadable or unrecognized prefix)")
    print(f"[loader] loaded {len(images)} images from NEU-DET layout ({images_dir})")

    return np.array(images), np.array(labels), CLASS_NAMES, filenames


def _load_neu_cls(data_dir: str):
    """One folder per class, e.g. 'data/raw/Crazing/Cr_1.bmp'."""
    images, labels, filenames = [], [], []

    class_names = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    if not class_names:
        raise FileNotFoundError(
            f"'{data_dir}' has neither an IMAGES/ subfolder (NEU-DET) "
            f"nor per-class subfolders (NEU-CLS). See README for the "
            f"expected layout."
        )

    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls)
        files = sorted([
            f for f in os.listdir(cls_dir) if f.lower().endswith(IMG_EXTS)
        ])
        for fname in files:
            img = cv2.imread(os.path.join(cls_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            images.append(img)
            labels.append(idx)
            filenames.append(fname)

    print(f"[loader] loaded {len(images)} images from NEU-CLS layout ({data_dir})")
    return np.array(images), np.array(labels), class_names, filenames
