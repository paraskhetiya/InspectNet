"""Inference engine — prediction + Grad-CAM explanation.

Loads a trained model once at startup and exposes two functions:
  predict(image_bytes) -> {defect_type, confidence, inference_time_ms}
  predict_with_gradcam(image_bytes) -> above + heatmap_base64

Grad-CAM algorithm (the 6 steps):
  1. Forward pass through the model
  2. Compute gradients of the predicted class score w.r.t. the last
     convolutional layer's feature maps
  3. Global-average-pool those gradients to get per-channel weights
  4. Weighted sum of feature maps using those weights
  5. ReLU (we only care about features with positive influence)
  6. Upsample the heatmap to input image size and overlay
"""

import io
import time
import base64
import logging

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenet_preprocess,
)

log = logging.getLogger(__name__)

CLASS_NAMES = [
    "Crazing", "Inclusion", "Patches",
    "Pitted_Surface", "Rolled-in_Scale", "Scratches",
]


class DefectPredictor:
    """Wraps a trained Keras model for inference + Grad-CAM."""

    def __init__(self, model_path: str, class_names: list[str] | None = None):
        self.class_names = class_names or CLASS_NAMES
        log.info(f"loading trained model weights from {model_path}")
        try:
            self.model = tf.keras.models.load_model(model_path, compile=False)
        except Exception:
            self.model = tf.keras.models.load_model(model_path)

        self.input_shape = self.model.input_shape[1:3]  # (H, W)
        self.num_channels = self.model.input_shape[3]
        self._is_transfer = self.num_channels == 3
        log.info(f"model loaded: input={self.model.input_shape}, "
                 f"transfer={self._is_transfer}")

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Convert raw bytes to a model-ready tensor.

        Matches the exact preprocessing used during training:
          - transfer model: mobilenet preprocess_input ([-1, 1])
          - custom CNN: simple /255 ([0, 1])

        Getting this wrong is a classic inference bug — the model
        sees different value ranges at train vs inference time.
        """
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
        img = img.resize((self.input_shape[1], self.input_shape[0]))
        arr = np.array(img, dtype=np.float32)

        if self._is_transfer:
            # stack to 3 channels, then apply mobilenet normalization
            arr = np.stack([arr] * 3, axis=-1)  # (H, W, 3)
            arr = arr[np.newaxis, ...]  # (1, H, W, 3)
            arr = mobilenet_preprocess(arr)
        else:
            arr = arr / 255.0
            arr = arr.reshape(1, self.input_shape[0], self.input_shape[1], 1)

        return arr

    def predict(self, image_bytes: bytes) -> dict:
        """Classify a single image."""
        tensor = self._preprocess(image_bytes)

        t0 = time.perf_counter()
        preds = self.model.predict(tensor, verbose=0)
        elapsed = (time.perf_counter() - t0) * 1000

        idx = int(np.argmax(preds[0]))
        return {
            "defect_type": self.class_names[idx],
            "confidence": round(float(preds[0][idx]), 4),
            "inference_time_ms": round(elapsed, 1),
        }

    def _find_last_conv(self):
        """Walk through model layers (including nested) to find the
        last Conv2D. For MobileNetV2 this is typically 'Conv_1'."""
        last = None

        def _walk(model):
            nonlocal last
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.Conv2D):
                    last = layer
                elif isinstance(layer, tf.keras.Model):
                    _walk(layer)

        _walk(self.model)
        if last is None:
            raise ValueError("no Conv2D layer found in model")
        return last

    def _make_grad_model(self, conv_layer):
        """Build a model that outputs both conv activations and predictions.

        This handles the nested model case (MobileNetV2 wrapped inside
        a functional model) which is a bit annoying to deal with.
        """
        # simple case: conv layer is directly in the top-level model
        if conv_layer in self.model.layers:
            return tf.keras.Model(
                inputs=self.model.input,
                outputs=[conv_layer.output, self.model.output],
            )

        # nested case: find the sub-model containing this layer
        base = None
        base_idx = None
        for i, layer in enumerate(self.model.layers):
            if isinstance(layer, tf.keras.Model):
                try:
                    layer.get_layer(conv_layer.name)
                    base = layer
                    base_idx = i
                    break
                except ValueError:
                    continue

        if base is None:
            raise ValueError(f"can't find layer '{conv_layer.name}' in model")

        # extract conv output + base output from the sub-model
        extractor = tf.keras.Model(
            inputs=base.input,
            outputs=[
                base.get_layer(conv_layer.name).output,
                base.output,
            ],
        )

        inp = tf.keras.Input(shape=self.model.input_shape[1:])
        conv_out, x = extractor(inp)

        # re-attach the remaining layers on top
        for layer in self.model.layers[base_idx + 1:]:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x)

        return tf.keras.Model(inputs=inp, outputs=[conv_out, x])

    def predict_with_gradcam(self, image_bytes: bytes) -> dict:
        """Classify + produce Grad-CAM heatmap overlay.

        Returns the usual prediction dict plus a base64-encoded PNG
        of the heatmap overlaid on the original image.
        """
        tensor = tf.constant(self._preprocess(image_bytes))

        conv_layer = self._find_last_conv()
        grad_model = self._make_grad_model(conv_layer)

        t0 = time.perf_counter()
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(tensor, training=False)
            class_idx = tf.argmax(preds[0])
            class_score = preds[0][class_idx]

        # step 2: gradients of class score w.r.t. conv feature maps
        grads = tape.gradient(class_score, conv_out)
        elapsed = (time.perf_counter() - t0) * 1000

        # step 3: global average pooling of gradients -> channel weights
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))

        # step 4: weighted combination of feature maps
        heatmap = conv_out[0] @ weights[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # step 5: ReLU — only positive influence matters
        heatmap = tf.nn.relu(heatmap)
        heatmap = (heatmap / (tf.reduce_max(heatmap) + 1e-8)).numpy()

        # step 6: upsample and overlay
        heatmap_resized = tf.image.resize(
            heatmap[..., np.newaxis], self.input_shape
        ).numpy()[:, :, 0]

        colored = cm.jet(heatmap_resized)[:, :, :3]
        # get the original grayscale image for overlay
        original = tensor.numpy()[0]
        if original.shape[-1] == 3:
            # take one channel since it's grayscale repeated
            original = original[:, :, 0]
        # rescale to [0, 1] for display
        original = (original - original.min()) / (original.max() - original.min() + 1e-8)
        original_rgb = np.stack([original] * 3, axis=-1)

        overlay = np.clip(0.6 * original_rgb + 0.4 * colored, 0, 1)

        # render to PNG
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(overlay)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=100)
        plt.close(fig)
        buf.seek(0)

        idx = int(class_idx.numpy())
        return {
            "defect_type": self.class_names[idx],
            "confidence": round(float(preds[0][idx].numpy()), 4),
            "inference_time_ms": round(elapsed, 1),
            "heatmap_base64": base64.b64encode(buf.read()).decode("utf-8"),
        }
