"""CNN architectures for surface defect classification."""

import tensorflow as tf
from tensorflow.keras import layers, models, applications


def build_cnn(
    input_shape: tuple = (128, 128, 1),
    num_classes: int = 6,
    dropout_rate: float = 0.3,
    light: bool = True,
) -> tf.keras.Model:
    """Build a custom CNN for defect classification.

    Args:
        input_shape: Input dimensions (H, W, C).
        num_classes: Number of output classes.
        dropout_rate: Dropout probability.
        light: Use smaller architecture for small datasets.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    if light:
        filters = [16, 32, 64]
        for i, f in enumerate(filters, 1):
            x = inputs if i == 1 else x
            x = layers.Conv2D(f, (3, 3), padding="same", name=f"conv{i}")(x)
            x = layers.BatchNormalization(name=f"bn{i}")(x)
            x = layers.ReLU(name=f"relu{i}")(x)
            x = layers.MaxPooling2D((2, 2), name=f"pool{i}")(x)

        x = layers.GlobalAveragePooling2D(name="global_pool")(x)
        x = layers.Dense(64, activation="relu", name="dense1")(x)
        x = layers.Dropout(dropout_rate, name="dropout")(x)
        outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
        model = models.Model(inputs, outputs, name="DefectCNN_Light")
    else:
        filters = [32, 64, 128, 256]
        for i, f in enumerate(filters, 1):
            x = inputs if i == 1 else x
            x = layers.Conv2D(f, (3, 3), padding="same", name=f"conv{i}")(x)
            x = layers.BatchNormalization(name=f"bn{i}")(x)
            x = layers.ReLU(name=f"relu{i}")(x)
            x = layers.MaxPooling2D((2, 2), name=f"pool{i}")(x)

        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(256, activation="relu", name="dense1")(x)
        x = layers.Dropout(dropout_rate, name="dropout")(x)
        outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
        model = models.Model(inputs, outputs, name="DefectCNN_Full")

    return model


def build_transfer_model(
    input_shape: tuple = (128, 128, 3),
    num_classes: int = 6,
    dropout_rate: float = 0.5,
) -> tf.keras.Model:
    """Build a MobileNetV2-based transfer learning model.

    Args:
        input_shape: Must be (H, W, 3) for MobileNetV2.
        num_classes: Number of output classes.
        dropout_rate: Dropout probability.
    """
    base_model = applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(256, activation="relu", name="dense1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return models.Model(inputs, outputs, name="TransferMobileNetV2")
