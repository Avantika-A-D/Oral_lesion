"""Split-aware TensorFlow input pipeline for the Phase 1 image manifest."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.preprocessing.augment import augment_image
from src.preprocessing.tiling import tile_image
from src.preprocessing.transforms import preprocess_image

DEFAULT_MANIFEST = Path("data/manifests/split_manifest.csv")
DEFAULT_CONFIG = Path("configs/preprocess.yaml")
REQUIRED_MANIFEST_COLUMNS = {"image_id", "path", "label", "split"}
VALID_SPLITS = {"train", "val", "test"}


def read_manifest_split(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    *,
    split: str,
    classes: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Read and validate one split without loading TensorFlow."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}")
    manifest = pd.read_csv(manifest_path)
    missing = REQUIRED_MANIFEST_COLUMNS.difference(manifest.columns)
    if missing:
        raise ValueError(f"manifest is missing required columns: {sorted(missing)}")
    if not manifest["split"].isin(VALID_SPLITS).all():
        raise ValueError("manifest contains an unsupported split")
    unknown_labels = set(manifest["label"].dropna()).difference(classes)
    if unknown_labels:
        raise ValueError(f"manifest contains labels absent from config: {sorted(unknown_labels)}")
    selected = manifest.loc[manifest["split"] == split].copy()
    if selected.empty:
        raise ValueError(f"manifest has no rows for split {split!r}")
    # Phase 1 on Windows wrote backslash paths; forward slashes work on every OS.
    selected["path"] = selected["path"].astype(str).str.replace("\\", "/", regex=False)
    missing_paths = [
        path
        for path in selected["path"].astype(str)
        if not Path(path).is_file()
    ]
    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} image paths from split {split!r} do not exist; "
            f"first missing path: {missing_paths[0]}"
        )
    return selected.reset_index(drop=True)


def _load_config(config: Mapping[str, Any] | str | Path | None) -> dict[str, Any]:
    if config is None:
        config = DEFAULT_CONFIG
    if isinstance(config, Mapping):
        return dict(config)
    with Path(config).open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError("preprocessing config must contain a YAML mapping")
    return loaded


def _require_tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "The tf.data pipeline requires the pinned TensorFlow dependency. "
            "Use a TensorFlow-supported Python runtime (3.10-3.13)."
        ) from exc
    return tf


def _tissue_fraction(patch: np.ndarray) -> float:
    """Fraction of non-white pixels (glass/background is near white in H&E)."""
    return float((patch.min(axis=2) < 220).mean())


def _select_tiles(patches: np.ndarray, min_fraction: float) -> np.ndarray:
    if min_fraction <= 0 or len(patches) == 1:
        return patches
    fractions = np.array([_tissue_fraction(p) for p in patches])
    keep = fractions >= min_fraction
    if not keep.any():                       # never drop an image entirely: keep the single best tile
        return patches[[int(fractions.argmax())]]
    return patches[keep]


def _preprocess_patch(patch, image_size, cfg, stain):
    """Resize/denoise/(stain-normalize) one patch; blank patches fall back to no stain norm."""
    common = dict(image_size=image_size, denoise=cfg["denoise"], normalization="efficientnet")
    if stain["enabled"]:
        try:
            return preprocess_image(
                patch,
                stain_normalization=True,
                reference_stain_matrix=stain.get("reference_stain_matrix"),
                **common,
            )
        except ValueError:                   # e.g. "insufficient stained pixels" on glass tiles
            pass
    return preprocess_image(patch, **common)


def build_dataset(
    manifest_path: str | Path | None = None,
    *,
    split: str,
    config: Mapping[str, Any] | str | Path | None = None,
    return_ids: bool = False,
):
    """Build a batched tf.data.Dataset of (image, integer_label) pairs.

    Order of stages (important):
      decode+deterministic transforms -> cache (uint8, compact) -> shuffle (train) ->
      cast to float32 -> augmentation (train only) -> optional [0,1] scaling -> batch.
    Shuffling happens AFTER the cache, otherwise the cache would freeze the epoch-1 order.
    With return_ids=True each element is (image, label, parent_image_id), so tile
    predictions can be aggregated per image (see tiling.aggregate_patch_predictions).
    """
    cfg = _load_config(config)
    classes = cfg["classes"]
    selected_manifest = manifest_path or cfg.get("manifest", DEFAULT_MANIFEST)
    rows = read_manifest_split(selected_manifest, split=split, classes=classes)
    tf = _require_tensorflow()

    label_lookup = {name: index for index, name in enumerate(classes)}
    paths = rows["path"].astype(str).to_numpy()
    labels = rows["label"].map(label_lookup).to_numpy(dtype=np.int32)
    ids = rows["image_id"].astype(str).to_numpy()
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels, ids))

    image_size = tuple(int(value) for value in cfg["image_size"])
    tiling = cfg["tiling"]
    stain = cfg["stain"]
    min_tissue = float(tiling.get("min_tissue_fraction", 0.0))

    def decode_and_transform(path, label, image_id):
        def load_images(path_tensor):
            path_value = path_tensor.numpy()
            if isinstance(path_value, np.ndarray):
                path_value = path_value.item()
            if isinstance(path_value, bytes):
                path_value = path_value.decode("utf-8")
            with Image.open(path_value) as opened:
                rgb = np.asarray(opened.convert("RGB"))
            if tiling["enabled"]:
                patches, _ = tile_image(
                    rgb,
                    tile_size=int(tiling["patch_size"]),
                    stride=int(tiling["stride"]),
                )
                patches = _select_tiles(patches, min_tissue)
            else:
                patches = rgb[None, ...]
            out = np.stack([_preprocess_patch(p, image_size, cfg, stain) for p in patches])
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)   # compact cache

        images = tf.py_function(load_images, [path], Tout=tf.uint8)
        images.set_shape([None, image_size[0], image_size[1], 3])
        count = tf.shape(images)[0]
        return tf.data.Dataset.from_tensor_slices(
            (images, tf.repeat(tf.reshape(label, [1]), count), tf.repeat(tf.reshape(image_id, [1]), count))
        )

    dataset = dataset.flat_map(decode_and_transform)
    cache_setting = cfg.get("cache", True)
    if cache_setting:
        dataset = dataset.cache("" if cache_setting is True else str(cache_setting))

    if split == "train" and cfg.get("shuffle", True):
        dataset = dataset.shuffle(
            buffer_size=max(len(rows), int(cfg["shuffle_buffer"])),
            seed=int(cfg["seed"]),
            reshuffle_each_iteration=True,
        )

    augmentation = cfg["augmentation"]
    augment_train = split == "train" and bool(augmentation["enabled"])
    scale_unit = cfg["normalization"] == "zero_one"
    seed_generator = np.random.default_rng(int(cfg["seed"]))

    def finish(image, label, image_id):
        image = tf.cast(image, tf.float32)
        if augment_train:
            def apply_augmentation(value):
                seed = int(seed_generator.integers(0, np.iinfo(np.int32).max))
                return augment_image(
                    value.numpy(), split="train", config=augmentation, seed=seed
                ).astype(np.float32)

            image = tf.py_function(apply_augmentation, [image], Tout=tf.float32)
            image.set_shape([image_size[0], image_size[1], 3])
        if scale_unit:
            image = image / 255.0
        return image, label, image_id

    dataset = dataset.map(
        finish,
        num_parallel_calls=1 if augment_train else tf.data.AUTOTUNE,
        deterministic=True,
    )
    if not return_ids:
        dataset = dataset.map(lambda image, label, image_id: (image, label))
    dataset = dataset.batch(
        int(cfg["batch_size"]),
        drop_remainder=bool(cfg.get("drop_remainder", False)),
    )
    return dataset.prefetch(tf.data.AUTOTUNE)
