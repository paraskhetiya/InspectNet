"""Evaluation utilities for the defect classification model."""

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
    """Evaluate model on test set and print classification report."""
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    precision = precision_score(y_true, y_pred, average="macro")
    recall = recall_score(y_true, y_pred, average="macro")

    print("\n" + "=" * 60)
    print("  Test Set Evaluation Results")
    print("=" * 60)
    print(f"  Accuracy:        {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Macro F1-Score:  {f1:.4f}  ({f1*100:.1f}%)")
    print(f"  Precision (avg): {precision:.4f}  ({precision*100:.1f}%)")
    print(f"  Recall (avg):    {recall:.4f}  ({recall*100:.1f}%)")
    print("=" * 60)
    print("\n" + classification_report(y_true, y_pred, target_names=class_names))

    plot_confusion_matrix(y_true, y_pred, class_names)

    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


def plot_confusion_matrix(y_true, y_pred, class_names, save_dir="models"):
    """Save confusion matrix heatmap to disk."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


def plot_training_history(history, save_dir="models"):
    """Save training loss/accuracy curves to disk."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train")
    axes[0].plot(history.history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="Train")
    axes[1].plot(history.history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "training_history.png"), dpi=150)
    plt.close()
