"""Inference engine for defect classification with Grad-CAM support."""

import io
import time
import base64

import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

CLASS_NAMES = [
    "Crazing", "Inclusion", "Patches",
    "Pitted_Surface", "Rolled-in_Scale", "Scratches",
]


class DefectPredictor:
    """Loads a trained Keras model and provides prediction + Grad-CAM."""

    def __init__(self, model_path: str, class_names: list[str] | None = None):
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = class_names or CLASS_NAMES
        self.input_shape = self.model.input_shape[1:3]
        self.num_channels = self.model.input_shape[3]

    def _preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Convert raw image bytes to a model-ready tensor."""
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
        img = img.resize((self.input_shape[1], self.input_shape[0]))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = arr.reshape(1, self.input_shape[0], self.input_shape[1], 1)
        if self.num_channels == 3:
            arr = np.repeat(arr, 3, axis=-1)
        return arr

    def predict(self, image_bytes: bytes) -> dict:
        """Classify a single image and return defect type with confidence."""
        img_tensor = self._preprocess_image(image_bytes)

        start = time.perf_counter()
        predictions = self.model.predict(img_tensor, verbose=0)
        elapsed_ms = (time.perf_counter() - start) * 1000

        class_idx = int(np.argmax(predictions[0]))
        return {
            "defect_type": self.class_names[class_idx],
            "confidence": round(float(predictions[0][class_idx]), 4),
            "inference_time_ms": round(elapsed_ms, 1),
        }

    def _get_last_conv_layer(self):
        """Recursively find the last Conv2D layer (handles nested models)."""
        last_conv = None

        def _search(model):
            nonlocal last_conv
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.Conv2D):
                    last_conv = layer
                elif isinstance(layer, tf.keras.Model):
                    _search(layer)

        _search(self.model)
        if last_conv is None:
            raise ValueError("No Conv2D layer found in model")
        return last_conv

    def _build_gradcam_model(self, target_layer):
        """Build a model exposing both conv activations and predictions."""
        if target_layer in self.model.layers:
            return tf.keras.Model(
                inputs=self.model.input,
                outputs=[target_layer.output, self.model.output],
            )

        # For nested models (e.g. MobileNetV2 inside transfer model)
        base_model, base_idx = None, None
        for i, layer in enumerate(self.model.layers):
            if isinstance(layer, tf.keras.Model):
                try:
                    layer.get_layer(target_layer.name)
                    base_model, base_idx = layer, i
                    break
                except ValueError:
                    continue

        if base_model is None:
            raise ValueError(f"Cannot locate layer '{target_layer.name}'")

        base_extractor = tf.keras.Model(
            inputs=base_model.input,
            outputs=[
                base_model.get_layer(target_layer.name).output,
                base_model.output,
            ],
        )

        new_input = tf.keras.Input(shape=self.model.input_shape[1:])
        conv_out, x = base_extractor(new_input)
        for layer in self.model.layers[base_idx + 1:]:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x)

        return tf.keras.Model(inputs=new_input, outputs=[conv_out, x])

    def predict_with_gradcam(
        self, image_bytes: bytes, last_conv_layer_name: str | None = None
    ) -> dict:
        """Classify an image and produce a Grad-CAM heatmap overlay."""
        img_tensor = tf.constant(self._preprocess_image(image_bytes))

        if last_conv_layer_name is None:
            target_layer = self._get_last_conv_layer()
        else:
            target_layer = None
            try:
                target_layer = self.model.get_layer(last_conv_layer_name)
            except ValueError:
                for layer in self.model.layers:
                    if isinstance(layer, tf.keras.Model):
                        try:
                            target_layer = layer.get_layer(last_conv_layer_name)
                            break
                        except ValueError:
                            continue
            if target_layer is None:
                raise ValueError(f"Layer '{last_conv_layer_name}' not found")

        grad_model = self._build_gradcam_model(target_layer)

        start = time.perf_counter()
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor, training=False)
            class_idx = tf.argmax(predictions[0])
            class_score = predictions[0][class_idx]

        grads = tape.gradient(class_score, conv_outputs)
        elapsed_ms = (time.perf_counter() - start) * 1000

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.nn.relu(heatmap)
        heatmap = (heatmap / (tf.reduce_max(heatmap) + 1e-8)).numpy()

        heatmap_resized = tf.image.resize(
            heatmap[..., np.newaxis], self.input_shape
        ).numpy()[:, :, 0]

        heatmap_colored = cm.jet(heatmap_resized)[:, :, :3]
        original = img_tensor.numpy()[0, :, :, 0]
        original_rgb = np.stack([original] * 3, axis=-1)
        overlay = np.clip(0.6 * original_rgb + 0.4 * heatmap_colored, 0, 1)

        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(overlay)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=100)
        plt.close(fig)
        buf.seek(0)

        class_idx_int = int(class_idx.numpy())
        return {
            "defect_type": self.class_names[class_idx_int],
            "confidence": round(float(predictions[0][class_idx_int].numpy()), 4),
            "inference_time_ms": round(elapsed_ms, 1),
            "heatmap_base64": base64.b64encode(buf.read()).decode("utf-8"),
        }
