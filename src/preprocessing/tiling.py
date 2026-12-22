"""Patch extraction and parent-image prediction aggregation."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_image(
    image: np.ndarray,
    *,
    tile_size: int,
    stride: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract row-major RGB patches, padding images smaller than one patch."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    stride = tile_size if stride is None else stride
    if tile_size <= 0 or stride <= 0 or stride > tile_size:
        raise ValueError("tile_size and stride must be positive, with stride <= tile_size")

    height, width = array.shape[:2]
    pad_height = max(0, tile_size - height)
    pad_width = max(0, tile_size - width)
    if pad_height or pad_width:
        array = np.pad(
            array,
            ((0, pad_height), (0, pad_width), (0, 0)),
            mode="edge",
        )
    height, width = array.shape[:2]
    positions = [
        (x, y)
        for y in _tile_starts(height, tile_size, stride)
        for x in _tile_starts(width, tile_size, stride)
    ]
    patches = np.stack(
        [array[y : y + tile_size, x : x + tile_size] for x, y in positions]
    )
    return patches, positions


def expand_manifest_to_patches(
    manifest: pd.DataFrame,
    *,
    tile_size: int,
    stride: int | None = None,
) -> pd.DataFrame:
    """Expand each manifest row into patch rows while preserving its split/group."""
    required = {"image_id", "path", "width", "height", "split"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing required columns: {sorted(missing)}")
    if not manifest["split"].isin({"train", "val", "test"}).all():
        raise ValueError("manifest contains an unsupported split")
    stride = tile_size if stride is None else stride
    if tile_size <= 0 or stride <= 0 or stride > tile_size:
        raise ValueError("tile_size and stride must be positive, with stride <= tile_size")

    rows: list[dict[str, object]] = []
    for row in manifest.to_dict(orient="records"):
        positions = [
            (x, y)
            for y in _tile_starts(max(int(row["height"]), tile_size), tile_size, stride)
            for x in _tile_starts(max(int(row["width"]), tile_size), tile_size, stride)
        ]
        for patch_index, (x, y) in enumerate(positions):
            patch_row = dict(row)
            patch_row.update(
                parent_image_id=row["image_id"],
                image_id=f"{row['image_id']}__patch_{patch_index:04d}",
                patch_index=patch_index,
                patch_x=x,
                patch_y=y,
                patch_size=tile_size,
            )
            rows.append(patch_row)
    return pd.DataFrame(rows)


def aggregate_patch_predictions(
    image_ids: Sequence[str],
    predictions: np.ndarray,
    *,
    method: str = "mean",
) -> dict[str, np.ndarray]:
    """Aggregate patch probabilities by parent image using mean or max pooling."""
    values = np.asarray(predictions, dtype=np.float32)
    if values.ndim != 2 or len(image_ids) != len(values) or not len(values):
        raise ValueError("predictions must be a non-empty (patches, classes) array")
    if method not in {"mean", "max"}:
        raise ValueError(f"unsupported aggregation method: {method!r}")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("predictions must contain finite, non-negative values")

    grouped: dict[str, list[np.ndarray]] = {}
    for image_id, prediction in zip(image_ids, values, strict=True):
        grouped.setdefault(str(image_id), []).append(prediction)
    result: dict[str, np.ndarray] = {}
    for image_id, group in grouped.items():
        aggregate = np.mean(group, axis=0) if method == "mean" else np.max(group, axis=0)
        total = float(aggregate.sum())
        if total <= 0:
            raise ValueError(f"predictions for {image_id!r} sum to zero")
        result[image_id] = (aggregate / total).astype(np.float32)
    return result
