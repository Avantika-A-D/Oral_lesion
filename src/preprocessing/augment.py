"""Online training-only image augmentation."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from PIL import Image, ImageOps


def augment_image(
    image: np.ndarray,
    *,
    split: str,
    config: Mapping[str, object],
    seed: int | None = None,
) -> np.ndarray:
    """Apply configured geometric augmentation only to training images."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unsupported split: {split!r}")

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if split != "train" or not bool(config.get("enabled", True)):
        return array.copy()

    rotation = config.get("rotation_degrees", [-20.0, 20.0])
    zoom_range = config.get("zoom_range", [0.8, 1.2])
    if not isinstance(rotation, (list, tuple)) or len(rotation) != 2:
        raise ValueError("rotation_degrees must be a two-value range")
    if not isinstance(zoom_range, (list, tuple)) or len(zoom_range) != 2:
        raise ValueError("zoom_range must be a two-value range")
    rotation_low, rotation_high = map(float, rotation)
    zoom_low, zoom_high = map(float, zoom_range)
    if rotation_low > rotation_high or zoom_low <= 0 or zoom_low > zoom_high:
        raise ValueError("augmentation ranges are invalid")

    rng = np.random.default_rng(seed)
    is_unit_range = (
        np.issubdtype(array.dtype, np.floating)
        and array.size > 0
        and float(np.nanmin(array)) >= 0.0
        and float(np.nanmax(array)) <= 1.0
    )
    working = array.astype(np.float32, copy=False)
    if is_unit_range:
        working = working * 255.0
    pil_image = Image.fromarray(np.clip(working, 0, 255).astype(np.uint8), mode="RGB")

    if bool(config.get("flip_horizontal", True)) and rng.integers(0, 2):
        pil_image = ImageOps.mirror(pil_image)
    if bool(config.get("flip_vertical", True)) and rng.integers(0, 2):
        pil_image = ImageOps.flip(pil_image)

    angle = float(rng.uniform(rotation_low, rotation_high))
    if angle:
        pil_image = pil_image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR,
            expand=False,
        )

    zoom = float(rng.uniform(zoom_low, zoom_high))
    if not np.isclose(zoom, 1.0):
        width, height = pil_image.size
        resized_size = (max(1, round(width * zoom)), max(1, round(height * zoom)))
        scaled = pil_image.resize(resized_size, resample=Image.Resampling.BILINEAR)
        if zoom >= 1.0:
            left = (scaled.width - width) // 2
            top = (scaled.height - height) // 2
            pil_image = scaled.crop((left, top, left + width, top + height))
        else:
            canvas = Image.new("RGB", (width, height))
            left = (width - scaled.width) // 2
            top = (height - scaled.height) // 2
            canvas.paste(scaled, (left, top))
            pil_image = canvas

    result = np.asarray(pil_image, dtype=np.float32)
    if is_unit_range:
        result /= 255.0
    if np.issubdtype(array.dtype, np.integer):
        return np.rint(result).astype(array.dtype)
    return result.astype(array.dtype, copy=False)
