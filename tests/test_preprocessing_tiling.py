import numpy as np
import pandas as pd

from src.preprocessing.tiling import (
    aggregate_patch_predictions,
    expand_manifest_to_patches,
    tile_image,
)


def test_tiling_shape_positions_and_small_image_padding():
    image = np.arange(6 * 7 * 3, dtype=np.uint8).reshape(6, 7, 3)
    patches, positions = tile_image(image, tile_size=4, stride=3)
    assert patches.shape == (4, 4, 4, 3)
    assert positions == [(0, 0), (3, 0), (0, 2), (3, 2)]

    small, _ = tile_image(image[:2, :3], tile_size=4)
    assert small.shape == (1, 4, 4, 3)


def test_expanded_patches_keep_parent_split_and_group():
    manifest = pd.DataFrame(
        [
            {
                "image_id": "train-image",
                "path": "train.png",
                "patient_id": "patient-a",
                "width": 600,
                "height": 600,
                "split": "train",
            },
            {
                "image_id": "val-image",
                "path": "val.png",
                "patient_id": "patient-b",
                "width": 600,
                "height": 600,
                "split": "val",
            },
            {
                "image_id": "test-image",
                "path": "test.png",
                "patient_id": "patient-c",
                "width": 600,
                "height": 600,
                "split": "test",
            },
        ]
    )
    patches = expand_manifest_to_patches(manifest, tile_size=400, stride=400)
    assert patches.groupby("parent_image_id")["split"].nunique().eq(1).all()
    assert patches.groupby("parent_image_id")["patient_id"].nunique().eq(1).all()
    parent_splits = manifest.set_index("image_id")["split"].to_dict()
    for row in patches.itertuples():
        assert row.split == parent_splits[row.parent_image_id]


def test_patch_prediction_aggregation_returns_per_image_probabilities():
    output = aggregate_patch_predictions(
        ["a", "a", "b"],
        np.array([[0.8, 0.2], [0.4, 0.6], [0.1, 0.9]]),
    )
    np.testing.assert_allclose(output["a"], [0.6, 0.4])
    np.testing.assert_allclose(output["b"], [0.1, 0.9])
