"""Evaluation utilities — confusion matrix, per-class metrics, training curves.

The confusion matrix is the single most important artifact for a defect
classification project. In a QA context, per-class recall matters more
than overall accuracy: a missed defect (false negative) ships bad product,
while a false alarm just triggers a re-inspection.
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)


def evaluate_model(model, X_test, y_test, class_names) -> dict:
    """Run evaluation on the test set and print a full report.

    If accuracy > 97%, prints a warning — on NEU with a proper split
    you should expect 85-95%. Higher than that probably means leakage.
    """
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    prec = precision_score(y_true, y_pred, average="macro")
    rec = recall_score(y_true, y_pred, average="macro")

    print("\n" + "=" * 60)
    print("  TEST SET RESULTS")
    print("=" * 60)
    print(f"  accuracy:  {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  macro f1:  {f1:.4f}")
    print(f"  precision: {prec:.4f}")
    print(f"  recall:    {rec:.4f}")
    print("=" * 60)

    if acc > 0.97:
        print("\n  ⚠ accuracy > 97% — double-check for data leakage!")
        print("    NEU with a group-aware split typically gives 85-95%.")
        print("    If you're still getting near-perfect, the split might")
        print("    not be aggressive enough, or the model is memorizing.\n")

    # full sklearn report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)

    # per-class breakdown (easier to scan than the sklearn table)
    print("per-class recall (the metric that matters for QA):")
    per_class_recall = recall_score(y_true, y_pred, average=None)
    for cls, r in zip(class_names, per_class_recall):
        bar = "█" * int(r * 20)
        print(f"  {cls:20s} {r:.3f}  {bar}")
    print()

    # save report to file for README reference
    os.makedirs("models", exist_ok=True)
    with open("models/classification_report.txt", "w", encoding="utf-8") as f:
        f.write("InspectNet — Test Set Evaluation\n")
        f.write("=" * 50 + "\n")
        f.write(f"accuracy:  {acc:.4f}\n")
        f.write(f"macro f1:  {f1:.4f}\n")
        f.write(f"precision: {prec:.4f}\n")
        f.write(f"recall:    {rec:.4f}\n\n")
        f.write(report)

    plot_confusion_matrix(y_true, y_pred, class_names)

    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}


def plot_confusion_matrix(y_true, y_pred, class_names, save_dir="models"):
    """Heatmap of the confusion matrix. Saves to disk."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title("Confusion Matrix — Test Set")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[eval] confusion matrix saved to {out}")


def plot_training_history(history, save_dir="models"):
    """Loss and accuracy curves across all training phases."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="train", linewidth=1.5)
    axes[0].plot(history.history["val_loss"], label="val", linewidth=1.5)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="train", linewidth=1.5)
    axes[1].plot(history.history["val_accuracy"], label="val", linewidth=1.5)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, "training_history.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[eval] training curves saved to {out}")
