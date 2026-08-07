"""Grad-CAM sanity check on real test-set predictions.

The README claims Grad-CAM was checked on both correct and wrong
predictions — this is the script that actually does that, instead of
that being a claim I can't back up. Loads the trained model, runs it
over the held-out test split, picks a few correct and a few wrong
predictions per class (wrong ones first, since that's the interesting
case), and saves the heatmap overlays so you can eyeball whether the
model is looking at the actual defect or at something irrelevant.

Usage:
    python -m notebooks.02_gradcam_review --model models/defect_cnn.h5
"""

import os
import sys
import argparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.data.loader import CLASS_NAMES
from src.inference.predictor import DefectPredictor

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")


def _array_to_png_bytes(arr: np.ndarray) -> bytes:
    """X_test.npy stores (H, W, 1) float32 in [0, 255] — predictor.predict
    expects raw image bytes, same as it'd get from an API upload, so we
    round-trip through PNG instead of adding a second code path."""
    img = Image.fromarray(arr.squeeze().astype(np.uint8), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM review on test set")
    parser.add_argument("--model", default="models/defect_cnn.h5")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--n-correct", type=int, default=3)
    parser.add_argument("--n-wrong", type=int, default=3)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"no model at {args.model} — train one first")

    X_test = np.load(os.path.join(args.data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(args.data_dir, "y_test.npy"))
    y_true = np.argmax(y_test, axis=1)

    predictor = DefectPredictor(args.model, class_names=CLASS_NAMES)

    correct, wrong = [], []
    for i in range(len(X_test)):
        png = _array_to_png_bytes(X_test[i])
        result = predictor.predict_with_gradcam(png)
        pred_idx = CLASS_NAMES.index(result["defect_type"])
        entry = (i, pred_idx, result)
        if pred_idx == y_true[i]:
            correct.append(entry)
        else:
            wrong.append(entry)

    print(f"test set: {len(X_test)} images, {len(wrong)} misclassified "
          f"({len(wrong) / len(X_test):.1%})")

    picks = wrong[:args.n_wrong] + correct[:args.n_correct]
    if not picks:
        print("nothing to show")
        return

    fig, axes = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6))
    if len(picks) == 1:
        axes = axes.reshape(2, 1)

    for col, (i, pred_idx, result) in enumerate(picks):
        is_correct = pred_idx == y_true[i]
        heatmap_png = base64_decode_to_array(result["heatmap_base64"])

        axes[0, col].imshow(X_test[i].squeeze(), cmap="gray")
        axes[0, col].axis("off")
        axes[0, col].set_title(f"true: {CLASS_NAMES[y_true[i]]}", fontsize=9)

        axes[1, col].imshow(heatmap_png)
        axes[1, col].axis("off")
        tag = "OK" if is_correct else "WRONG"
        axes[1, col].set_title(
            f"[{tag}] pred: {result['defect_type']} ({result['confidence']:.2f})",
            fontsize=9, color=("green" if is_correct else "red"),
        )

    plt.suptitle("Grad-CAM: original (top) vs heatmap overlay (bottom)")
    plt.tight_layout()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out = os.path.join(FIGURES_DIR, "gradcam_review.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"saved {len(picks)} examples ({len(picks) - len(wrong[:args.n_wrong])} "
          f"correct, {min(len(wrong), args.n_wrong)} wrong) to {out}")


def base64_decode_to_array(b64_string: str) -> np.ndarray:
    import base64
    img = Image.open(io.BytesIO(base64.b64decode(b64_string)))
    return np.array(img)


if __name__ == "__main__":
    main()
