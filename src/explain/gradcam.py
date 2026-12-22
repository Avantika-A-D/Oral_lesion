"""Grad-CAM for the oral-lesion classifier.

Feature maps A = backbone(x) (EfficientNetB0 top activation, 7x7x1280 for 224 input).
Score = pre-softmax logit of the target class (the softmax saturates and hides gradients).
weights_k = mean over space of dScore/dA_k;  CAM = ReLU(sum_k weights_k * A_k), scaled to [0, 1].
"""
from __future__ import annotations
import numpy as np
import tensorflow as tf
from scipy.stats import spearmanr

from src.models.build import BACKBONE, HEAD, TO_255


def _has_layer(model, name: str) -> bool:
    try:
        model.get_layer(name); return True
    except ValueError:
        return False


def compute_gradcam(model, image: np.ndarray, class_index: int | None = None):
    """image: (H, W, 3) in the SAME scale the model was trained on (see preprocess.yaml).

    Returns (cam, class_index, probs): cam is (H, W) float32 in [0, 1]."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    x = tf.convert_to_tensor(img[None])
    if _has_layer(model, TO_255):
        x = model.get_layer(TO_255)(x)
    backbone, head = model.get_layer(BACKBONE), model.get_layer(HEAD)
    with tf.GradientTape() as tape:
        feats = backbone(x, training=False)
        tape.watch(feats)
        logits = head(feats, training=False)
        if class_index is None:
            class_index = int(tf.argmax(logits[0]))
        score = logits[:, class_index]
    grads = tape.gradient(score, feats)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * feats, axis=-1))[0].numpy()
    peak = cam.max()
    cam = cam / peak if peak > 1e-12 else np.zeros_like(cam)
    cam = tf.image.resize(cam[None, :, :, None], img.shape[:2], method="bilinear")[0, :, :, 0].numpy()
    probs = tf.nn.softmax(logits, axis=-1)[0].numpy()
    return np.clip(cam, 0.0, 1.0).astype(np.float32), int(class_index), probs


def _jet(v: np.ndarray) -> np.ndarray:
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def to_uint8(image: np.ndarray, normalization: str = "efficientnet") -> np.ndarray:
    a = np.asarray(image, dtype=np.float32)
    if normalization == "zero_one":
        a = a * 255.0
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def overlay_heatmap(image_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a jet-coloured CAM over an RGB uint8 image."""
    heat = _jet(np.clip(cam, 0, 1)) * 255.0
    out = (1 - alpha) * image_uint8.astype(np.float32) + alpha * heat
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def randomization_check(model, image: np.ndarray, class_index: int | None = None) -> float:
    """Sanity check (Adebayo et al.): CAM of the trained model vs CAM of a freshly initialised
    copy of the same architecture. A faithful explanation must CHANGE when weights are random.
    Returns Spearman rank correlation (near 1 = suspicious, near 0 = good)."""
    import keras
    clone = keras.models.clone_model(model)          # same graph, new random weights
    a, cls, _ = compute_gradcam(model, image, class_index)
    b, _, _ = compute_gradcam(clone, image, cls)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(spearmanr(a.ravel(), b.ravel()).statistic)
