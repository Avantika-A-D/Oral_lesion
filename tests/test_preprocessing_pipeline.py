import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from src.preprocessing import pipeline
from src.preprocessing.pipeline import build_dataset, read_manifest_split


def test_preprocess_config_exposes_phase_two_options():
    with open("configs/preprocess.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    assert config["image_size"] == [224, 224]
    assert config["denoise"] in {"none", "median", "nlm"}
    assert config["normalization"] in {"efficientnet", "zero_one"}
    assert {"enabled", "patch_size", "stride"} <= config["tiling"].keys()
    assert {"enabled", "method", "reference_stain_matrix"} <= config["stain"].keys()


def _manifest(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.fromarray(np.full((16, 20, 3), 120, dtype=np.uint8)).save(image_path)
    manifest_path = tmp_path / "split_manifest.csv"
    pd.DataFrame(
        [
            {
                "image_id": "sample",
                "path": str(image_path),
                "label": "Normal",
                "split": "train",
            },
            {
                "image_id": "sample-val",
                "path": str(image_path),
                "label": "Normal",
                "split": "val",
            },
        ]
    ).to_csv(manifest_path, index=False)
    return manifest_path


def test_manifest_reader_selects_only_requested_split(tmp_path):
    manifest = _manifest(tmp_path)
    selected = read_manifest_split(manifest, split="val", classes=["Normal", "OSCC"])
    assert selected["image_id"].tolist() == ["sample-val"]


def test_missing_tensorflow_is_reported_or_dataset_is_built(tmp_path):
    manifest = _manifest(tmp_path)
    config = {
        "classes": ["Normal", "OSCC"],
        "image_size": [224, 224],
        "denoise": "none",
        "normalization": "zero_one",
        "tiling": {"enabled": False},
        "stain": {"enabled": False},
        "shuffle": False,
        "shuffle_buffer": 8,
        "cache": False,
        "augmentation": {"enabled": False},
        "batch_size": 1,
        "seed": 42,
    }
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="tf.data pipeline requires"):
            build_dataset(manifest, split="val", config=config)
    else:
        dataset = build_dataset(manifest, split="val", config=config)
        images, labels = next(iter(dataset))
        assert tuple(images.shape) == (1, 224, 224, 3)
        assert tuple(labels.shape) == (1,)


def test_pipeline_rejects_empty_split(tmp_path):
    manifest = _manifest(tmp_path)
    with pytest.raises(ValueError, match="no rows for split"):
        read_manifest_split(manifest, split="test", classes=["Normal", "OSCC"])


def test_pipeline_uses_manifest_path_from_config(tmp_path, monkeypatch):
    manifest = _manifest(tmp_path)
    config = {
        "classes": ["Normal", "OSCC"],
        "manifest": str(manifest),
    }

    def stop_before_tensorflow():
        raise RuntimeError("TensorFlow boundary reached")

    monkeypatch.setattr(pipeline, "_require_tensorflow", stop_before_tensorflow)
    with pytest.raises(RuntimeError, match="TensorFlow boundary reached"):
        build_dataset(split="train", config=config)
