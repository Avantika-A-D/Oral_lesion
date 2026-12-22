import numpy as np
import pytest

from src.preprocessing.augment import augment_image


@pytest.mark.parametrize("split", ["val", "test"])
def test_validation_and_test_images_are_never_augmented(split):
    image = np.arange(24 * 24 * 3, dtype=np.uint8).reshape(24, 24, 3)
    config = {
        "enabled": True,
        "rotation_degrees": [-45, 45],
        "flip_horizontal": True,
        "flip_vertical": True,
        "zoom_range": [0.5, 1.5],
    }
    output = augment_image(image, split=split, config=config, seed=7)
    np.testing.assert_array_equal(output, image)


def test_training_augmentation_is_seeded_and_preserves_shape():
    image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    config = {
        "enabled": True,
        "rotation_degrees": [-20, 20],
        "flip_horizontal": True,
        "flip_vertical": True,
        "zoom_range": [0.8, 1.2],
    }
    first = augment_image(image, split="train", config=config, seed=11)
    second = augment_image(image, split="train", config=config, seed=11)
    assert first.shape == image.shape
    assert not np.array_equal(first, image)
    np.testing.assert_array_equal(first, second)


def test_disabled_augmentation_and_invalid_split():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    np.testing.assert_array_equal(
        augment_image(image, split="train", config={"enabled": False}), image
    )
    with pytest.raises(ValueError, match="unsupported split"):
        augment_image(image, split="validation", config={})
