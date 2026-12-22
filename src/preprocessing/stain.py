"""Optional Macenko stain normalization for H&E histopathology images."""
from __future__ import annotations

import numpy as np

DEFAULT_REFERENCE_STAIN_MATRIX = np.array(
    [[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]],
    dtype=np.float64,
)
DEFAULT_REFERENCE_CONCENTRATIONS = np.array([1.9705, 1.0308], dtype=np.float64)


def _estimate_stain_matrix(
    rgb: np.ndarray,
    *,
    alpha: float,
    beta: float,
) -> np.ndarray:
    optical_density = -np.log((rgb.reshape(-1, 3).astype(np.float64) + 1.0) / 255.0)
    tissue = optical_density[(optical_density > beta).any(axis=1)]
    if tissue.shape[0] < 3:
        raise ValueError("image has insufficient stained pixels for Macenko normalization")

    covariance = np.cov(tissue, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    plane = eigenvectors[:, np.argsort(eigenvalues)[-2:]]
    projected = tissue @ plane
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    low, high = np.percentile(angles, [alpha, 100.0 - alpha])
    stains = np.column_stack(
        (
            plane @ np.array([np.cos(low), np.sin(low)]),
            plane @ np.array([np.cos(high), np.sin(high)]),
        )
    )
    for index in range(stains.shape[1]):
        if stains[0, index] < 0:
            stains[:, index] *= -1
    if stains[0, 0] < stains[0, 1]:
        stains = stains[:, ::-1]
    norms = np.linalg.norm(stains, axis=0)
    if (norms == 0).any():
        raise ValueError("could not estimate a valid stain matrix")
    return stains / norms


def macenko_normalize(
    image: np.ndarray,
    *,
    reference_stain_matrix: np.ndarray | None = None,
    alpha: float = 1.0,
    beta: float = 0.15,
) -> np.ndarray:
    """Normalize RGB stain appearance using fixed reference H&E concentrations."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if not 0 < alpha < 50 or beta < 0:
        raise ValueError("alpha must be in (0, 50) and beta must be non-negative")
    if not np.isfinite(rgb).all():
        raise ValueError("image contains non-finite pixel values")
    rgb_float = np.clip(rgb.astype(np.float64), 0.0, 255.0)

    target = np.asarray(
        DEFAULT_REFERENCE_STAIN_MATRIX
        if reference_stain_matrix is None
        else reference_stain_matrix,
        dtype=np.float64,
    )
    if target.shape != (3, 2) or not np.isfinite(target).all():
        raise ValueError("reference_stain_matrix must be a finite 3x2 matrix")
    target_norms = np.linalg.norm(target, axis=0)
    if (target_norms == 0).any():
        raise ValueError("reference_stain_matrix columns must be non-zero")
    target = target / target_norms

    source = _estimate_stain_matrix(rgb_float, alpha=alpha, beta=beta)
    optical_density = -np.log((rgb_float.reshape(-1, 3) + 1.0) / 255.0)
    concentrations, _, _, _ = np.linalg.lstsq(source, optical_density.T, rcond=None)
    source_max = np.percentile(concentrations, 99, axis=1)
    if (source_max <= 1e-8).any():
        raise ValueError("could not estimate stain concentrations")
    normalized_concentrations = concentrations / source_max[:, None]
    normalized_concentrations *= DEFAULT_REFERENCE_CONCENTRATIONS[:, None]

    normalized_od = target @ normalized_concentrations
    normalized_rgb = 255.0 * np.exp(-normalized_od.T) - 1.0
    return np.clip(normalized_rgb.reshape(rgb.shape), 0.0, 255.0).astype(np.float32)
