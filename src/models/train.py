"""Training script for InspectNet defect classifier.

Two-phase training for the transfer model:
  Phase 1: backbone frozen, train only the dense head (lr=1e-3)
  Phase 2: unfreeze last 30 layers, fine-tune at lower lr (1e-4)

This is standard transfer learning practice — you don't want to
blast pretrained weights with large gradients from a randomly
initialized head.

Usage:
    python -m src.models.train --data-dir data/raw --epochs 50
    python -m src.models.train --model custom --epochs 80
    python -m src.models.train --run-baseline
"""

import os
import sys
import argparse

# Windows redirects stdout to cp1252 the moment it's not a real console
# (piped to a file, `| tee`, run under a job scheduler, ...), and this
# script prints things like "—" and warning glyphs. Force utf-8 so a
# redirected run doesn't die on UnicodeEncodeError partway through
# training instead of just being ugly in a legacy terminal.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import numpy as np
import tensorflow as tf
from src.data.loader import load_dataset_with_filenames, split_dataset, verify_dataset
from src.data.preprocess import (
    resize_images, normalize_for_transfer, normalize_for_custom,
    labels_to_onehot, build_augmentation_pipeline, save_processed_data,
)
from src.models.cnn import build_cnn, build_transfer_model, unfreeze_backbone
from src.evaluation.metrics import evaluate_model, plot_training_history


def parse_args():
    p = argparse.ArgumentParser(description="Train InspectNet defect classifier")
    p.add_argument("--epochs", type=int, default=50,
                   help="total epochs (phase1 + phase2 for transfer model)")
    p.add_argument("--batch-size", type=int, default=16,
                   help="small batch = more gradient updates per epoch, "
                        "good for small datasets")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--data-dir", type=str, default="data/raw")
    p.add_argument("--model-out", type=str, default="models/defect_cnn.keras")
    p.add_argument("--model", type=str, default="transfer",
                   choices=["transfer", "custom"],
                   help="transfer=MobileNetV2, custom=from-scratch CNN")
    p.add_argument("--fine-tune-layers", type=int, default=30,
                   help="how many backbone layers to unfreeze in phase 2")
    p.add_argument("--fine-tune-lr", type=float, default=1e-4,
                   help="learning rate for phase 2 (should be << phase 1)")
    p.add_argument("--run-baseline", action="store_true",
                   help="also train the from-scratch CNN for comparison")
    return p.parse_args()


def _make_dataset(X, y, batch_size, augment=False, aug_pipeline=None):
    """Wrap numpy arrays into a tf.data pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if augment:
        ds = ds.shuffle(len(X), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if augment and aug_pipeline is not None:
        ds = ds.map(
            lambda x, y: (aug_pipeline(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def train_transfer(X_train, y_train, X_val, y_val, X_test, y_test,
                   class_names, args):
    """Two-phase transfer learning with MobileNetV2."""
    num_classes = len(class_names)

    # need RGB for mobilenet
    if X_train.shape[-1] == 1:
        X_train = np.repeat(X_train, 3, axis=-1)
        X_val = np.repeat(X_val, 3, axis=-1)
        X_test = np.repeat(X_test, 3, axis=-1)

    # normalize for mobilenet ([-1, 1] range, not [0, 1])
    X_train = normalize_for_transfer(X_train)
    X_val = normalize_for_transfer(X_val)
    X_test = normalize_for_transfer(X_test)

    model = build_transfer_model(
        input_shape=(128, 128, 3),
        num_classes=num_classes,
        dropout_rate=0.4,
    )
    model.summary()

    # --- phase 1: frozen backbone, train the head ---
    phase1_epochs = min(20, args.epochs // 2)
    print(f"\n{'='*60}")
    print(f"  PHASE 1: frozen backbone, {phase1_epochs} epochs, lr={args.lr}")
    print(f"{'='*60}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    aug = build_augmentation_pipeline()
    train_ds = _make_dataset(X_train, y_train, args.batch_size,
                             augment=True, aug_pipeline=aug)
    val_ds = _make_dataset(X_val, y_val, args.batch_size)

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

    callbacks_p1 = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            args.model_out, monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    history1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=phase1_epochs, callbacks=callbacks_p1,
    )

    # --- phase 2: unfreeze top layers, fine-tune at lower lr ---
    phase2_epochs = args.epochs - phase1_epochs
    if phase2_epochs > 0:
        print(f"\n{'='*60}")
        print(f"  PHASE 2: fine-tuning last {args.fine_tune_layers} layers, "
              f"{phase2_epochs} epochs, lr={args.fine_tune_lr}")
        print(f"{'='*60}")

        unfreeze_backbone(model, num_layers=args.fine_tune_layers)

        # recompile with lower lr — important, you don't want to
        # wreck the pretrained weights with the phase 1 learning rate
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks_p2 = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                args.model_out, monitor="val_loss", save_best_only=True, verbose=1
            ),
        ]

        history2 = model.fit(
            train_ds, validation_data=val_ds,
            epochs=phase2_epochs, callbacks=callbacks_p2,
        )

        # merge histories for plotting
        for key in history1.history:
            history1.history[key].extend(history2.history.get(key, []))

    return model, history1, X_test, y_test


def train_custom(X_train, y_train, X_val, y_val, X_test, y_test,
                 class_names, args):
    """Train the from-scratch baseline CNN."""
    num_classes = len(class_names)

    # custom CNN uses [0, 1] normalization, single channel
    X_train = normalize_for_custom(X_train)
    X_val = normalize_for_custom(X_val)
    X_test = normalize_for_custom(X_test)

    model = build_cnn(
        input_shape=(128, 128, 1),
        num_classes=num_classes,
        dropout_rate=0.3,
    )
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    aug = build_augmentation_pipeline()
    train_ds = _make_dataset(X_train, y_train, args.batch_size,
                             augment=True, aug_pipeline=aug)
    val_ds = _make_dataset(X_val, y_val, args.batch_size)

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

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

    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs, callbacks=callbacks,
    )

    return model, history, X_test, y_test


def main():
    args = parse_args()

    print("=" * 60)
    print(f"  InspectNet Training | mode: {args.model}")
    print("=" * 60)

    # --- load and verify dataset ---
    print("\n[1/5] loading dataset...")
    images, labels, class_names, filenames = load_dataset_with_filenames(args.data_dir)
    verify_dataset(args.data_dir, class_names)
    num_classes = len(class_names)

    # --- preprocess (resize only, normalization happens per-model) ---
    print("\n[2/5] preprocessing...")
    images = resize_images(images, target_size=(128, 128))

    # group-aware split (this is the fix for the leakage problem)
    splits = split_dataset(images, labels, filenames)
    X_train = splits["X_train"]
    X_val = splits["X_val"]
    X_test = splits["X_test"]
    y_train_raw = splits["y_train"]
    y_val_raw = splits["y_val"]
    y_test_raw = splits["y_test"]

    y_train = labels_to_onehot(y_train_raw, num_classes)
    y_val = labels_to_onehot(y_val_raw, num_classes)
    y_test = labels_to_onehot(y_test_raw, num_classes)

    # save the splits for reproducibility
    save_processed_data(
        "data/processed",
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
    )

    # --- train ---
    print(f"\n[3/5] building {args.model} model...")
    if args.model == "transfer":
        model, history, X_test_final, y_test_final = train_transfer(
            X_train.copy(), y_train, X_val.copy(), y_val,
            X_test.copy(), y_test, class_names, args
        )
    else:
        model, history, X_test_final, y_test_final = train_custom(
            X_train.copy(), y_train, X_val.copy(), y_val,
            X_test.copy(), y_test, class_names, args
        )

    # --- evaluate ---
    print("\n[5/5] evaluating on test set...")
    results = evaluate_model(model, X_test_final, y_test_final, class_names)
    plot_training_history(history, save_dir="models")

    print(f"\nmodel saved to: {args.model_out}")

    # --- optional baseline comparison ---
    if args.run_baseline and args.model == "transfer":
        print("\n" + "=" * 60)
        print("  BASELINE: training from-scratch CNN for comparison")
        print("=" * 60)

        baseline_args = argparse.Namespace(**vars(args))
        baseline_args.model_out = "models/baseline_cnn.keras"
        baseline_args.model = "custom"

        baseline_model, baseline_hist, X_test_b, y_test_b = train_custom(
            X_train.copy(), y_train, X_val.copy(), y_val,
            X_test.copy(), y_test, class_names, baseline_args
        )
        baseline_results = evaluate_model(
            baseline_model, X_test_b, y_test_b, class_names
        )

        print("\n" + "=" * 60)
        print("  COMPARISON: Transfer vs Baseline")
        print("=" * 60)
        print(f"  Transfer (MobileNetV2):  acc={results['accuracy']:.4f}  "
              f"f1={results['f1']:.4f}")
        print(f"  Baseline (from-scratch): acc={baseline_results['accuracy']:.4f}  "
              f"f1={baseline_results['f1']:.4f}")
        diff = results['accuracy'] - baseline_results['accuracy']
        print(f"  Δ accuracy: {diff:+.4f} ({'transfer wins' if diff > 0 else 'baseline wins'})")
        print("=" * 60)


if __name__ == "__main__":
    main()
