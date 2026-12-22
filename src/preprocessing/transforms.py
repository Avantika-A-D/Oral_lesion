"""Deterministic image transforms used by the input pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

from src.preprocessing.stain import macenko_normalize

DenoiseMethod = Literal["none", "median", "nlm"]
Normalization = Literal["efficientnet", "zero_one"]


def _as_rgb_uint8(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return np.asarray(opened.convert("RGB"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("image must be an HxW grayscale, RGB, or RGBA image")
    if array.shape[2] == 4:
        array = array[:, :, :3]
    if np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all():
            raise ValueError("image contains non-finite pixel values")
        if array.size and array.max() <= 1.0 and array.min() >= 0.0:
            array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def denoise_image(image: np.ndarray, method: DenoiseMethod = "none") -> np.ndarray:
    """Apply the configured denoiser to an RGB image without changing its shape."""
    rgb = _as_rgb_uint8(image)
    if method == "none":
        return rgb
    if method == "median":
        return np.asarray(Image.fromarray(rgb).filter(ImageFilter.MedianFilter(size=3)))
    if method == "nlm":
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "Non-local-means denoising requires opencv-python-headless; "
                "install the Phase 2 requirements."
            ) from exc
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
        return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
    raise ValueError(f"unsupported denoise method: {method!r}")


def preprocess_image(
    image: Image.Image | np.ndarray | str | Path,
    *,
    image_size: tuple[int, int] = (224, 224),
    denoise: DenoiseMethod = "none",
    normalization: Normalization = "efficientnet",
    stain_normalization: bool = False,
    reference_stain_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Return a resized RGB float32 image using the selected model input range.

    EfficientNet's Keras preprocessing is intentionally a pass-through: the
    application model includes its own input rescaling and expects [0, 255].
    """
    if len(image_size) != 2 or any(int(side) <= 0 for side in image_size):
        raise ValueError("image_size must contain two positive dimensions")
    if normalization not in ("efficientnet", "zero_one"):
        raise ValueError(f"unsupported normalization: {normalization!r}")

    rgb = denoise_image(_as_rgb_uint8(image), denoise)
    if stain_normalization:
        rgb = macenko_normalize(rgb, reference_stain_matrix=reference_stain_matrix)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    resized = Image.fromarray(rgb).resize(
        (int(image_size[1]), int(image_size[0])),
        resample=Image.Resampling.BILINEAR,
    )
    result = np.asarray(resized, dtype=np.float32)
    if normalization == "zero_one":
        result /= 255.0
    return result
