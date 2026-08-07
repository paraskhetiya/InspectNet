"""CNN architectures for surface defect classification.

Two options:
  1. build_transfer_model() — MobileNetV2 backbone + custom head
     Supports two-phase training (freeze then fine-tune)
  2. build_cnn() — small from-scratch CNN as a baseline comparison

The baseline exists so we can quantify how much transfer learning
actually helps. Spoiler: a lot, because ImageNet's low-level edge and
texture filters transfer well even to grayscale industrial images.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, applications


def build_cnn(
    input_shape: tuple = (128, 128, 1),
    num_classes: int = 6,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Small from-scratch CNN — our baseline.

    Deliberately simple: 3 conv blocks + GAP + dense head.
    Not meant to win any competitions, just to show what you get
    without pretrained features.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    filters = [16, 32, 64]
    x = inputs
    for i, f in enumerate(filters, 1):
        x = layers.Conv2D(f, (3, 3), padding="same", name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{i}")(x)

    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return models.Model(inputs, outputs, name="BaselineCNN")


def build_transfer_model(
    input_shape: tuple = (128, 128, 3),
    num_classes: int = 6,
    dropout_rate: float = 0.4,
) -> tf.keras.Model:
    """MobileNetV2 backbone with custom classification head.

    Backbone starts frozen — call unfreeze_backbone() after the
    initial training phase to fine-tune the top layers.

    Head is intentionally small (128 neurons not 256) because we only
    have 6 classes and ~1200 training images. Bigger head = more
    parameters to overfit on.
    """
    base = applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # freeze everything initially

    inputs = layers.Input(shape=input_shape, name="input_image")
    # training=False keeps batchnorm in inference mode even during training
    # (important when backbone is frozen — we don't want to update BN stats
    # with our tiny dataset)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(128, activation="relu", name="dense_head")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = models.Model(inputs, outputs, name="MobileNetV2_Transfer")
    # stash reference so we can unfreeze later
    model._backbone = base
    return model


def unfreeze_backbone(model: tf.keras.Model, num_layers: int = 30):
    """Unfreeze the last N layers of the MobileNetV2 backbone.

    Call this between phase 1 (frozen) and phase 2 (fine-tune) of training.
    The idea: top layers learn more task-specific features, so unfreezing
    them lets the model adapt to our defect textures while keeping the
    lower layers (generic edge/texture detectors) intact.

    Typical choice: unfreeze last 30 layers out of 155 total.
    """
    backbone = model._backbone
    # first make the whole backbone trainable
    backbone.trainable = True

    # then re-freeze everything except the last N layers
    for layer in backbone.layers[:-num_layers]:
        layer.trainable = False

    trainable_count = sum(1 for l in backbone.layers if l.trainable)
    print(f"[model] unfroze {trainable_count}/{len(backbone.layers)} "
          f"backbone layers for fine-tuning")
