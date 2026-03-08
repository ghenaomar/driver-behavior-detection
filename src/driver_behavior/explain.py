from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image


def generate_gradcam(
    model_path: str,
    image_path: str,
    output_path: str,
    image_size: tuple[int, int],
    target_layer_name: str | None = None,
) -> Path:
    model = tf.keras.models.load_model(model_path)
    img = Image.open(image_path).convert("RGB").resize(image_size)
    img_array = np.array(img, dtype=np.float32) / 255.0
    input_tensor = np.expand_dims(img_array, axis=0)

    target_layer = target_layer_name or _infer_last_conv_layer(model)
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(target_layer).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _save_overlay(img_array, heatmap, out_path)
    return out_path


def _infer_last_conv_layer(model: tf.keras.Model) -> str:
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found for Grad-CAM.")


def _save_overlay(image: np.ndarray, heatmap: np.ndarray, output_path: Path) -> None:
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (image.shape[1], image.shape[0])
    )
    heatmap_resized = np.array(heatmap_img) / 255.0

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image)
    ax.imshow(heatmap_resized, cmap="jet", alpha=0.4)
    ax.axis("off")
    ax.set_title("Grad-CAM Explanation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

