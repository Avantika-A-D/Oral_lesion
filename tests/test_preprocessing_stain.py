import numpy as np
import pytest

from src.preprocessing.stain import macenko_normalize


def _stained_image():
    rng = np.random.default_rng(3)
    palette = np.array([[145, 75, 120], [225, 175, 185], [110, 75, 155]], dtype=np.uint8)
    return palette[rng.integers(0, len(palette), size=(32, 32))]


def test_macenko_output_shape_range_and_finiteness():
    normalized = macenko_normalize(_stained_image())
    assert normalized.shape == (32, 32, 3)
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()
    assert 0 <= normalized.min() <= normalized.max() <= 255


def test_macenko_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="shape"):
        macenko_normalize(np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(ValueError, match="reference_stain_matrix"):
        macenko_normalize(_stained_image(), reference_stain_matrix=np.ones((2, 2)))
    with pytest.raises(ValueError, match="insufficient stained pixels"):
        macenko_normalize(np.full((8, 8, 3), 255, dtype=np.uint8))
