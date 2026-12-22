import numpy as np
import pytest

from src.preprocessing.transforms import denoise_image, preprocess_image


def _sample():
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)


def test_resize_shape_and_efficientnet_range():
    output = preprocess_image(_sample())
    assert output.shape == (224, 224, 3)
    assert output.dtype == np.float32
    assert 0 <= output.min() <= output.max() <= 255


def test_zero_one_normalization_range():
    output = preprocess_image(_sample(), normalization="zero_one")
    assert output.shape == (224, 224, 3)
    assert 0 <= output.min() <= output.max() <= 1


def test_none_and_median_denoising_preserve_shape():
    image = _sample()
    assert denoise_image(image, "none").shape == image.shape
    assert denoise_image(image, "median").shape == image.shape


def test_nlm_denoising_requires_or_uses_opencv():
    image = _sample()
    try:
        import cv2  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="opencv-python-headless"):
            denoise_image(image, "nlm")
    else:
        output = denoise_image(image, "nlm")
        assert output.shape == image.shape
        assert output.dtype == np.uint8


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError, match="unsupported normalization"):
        preprocess_image(_sample(), normalization="invalid")
    with pytest.raises(ValueError, match="unsupported denoise"):
        denoise_image(_sample(), "invalid")
