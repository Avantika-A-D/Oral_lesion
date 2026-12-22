"""Confidence, review flag and temperature-scaling calibration."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def confidence(probs: np.ndarray) -> np.ndarray:
    """Confidence score = probability of the predicted class."""
    return np.asarray(probs).max(axis=-1)


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Predictive entropy scaled to [0, 1] (1 = uniform over classes)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return (-(p * np.log(p)).sum(axis=-1) / np.log(p.shape[-1])).astype(np.float32)


def review_flag(probs: np.ndarray, threshold: float = 0.70) -> np.ndarray:
    """True where the case should go to specialist review (confidence below threshold)."""
    return confidence(probs) < float(threshold)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Single scalar T minimising NLL on held-out (validation) logits. Never fit on train or test."""
    logits = np.asarray(logits, dtype=np.float64); labels = np.asarray(labels, dtype=int)
    res = minimize_scalar(lambda lt: nll(logits, labels, float(np.exp(lt))),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    probs = np.asarray(probs); labels = np.asarray(labels, dtype=int)
    conf = probs.max(axis=1); correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def coverage_accuracy(probs: np.ndarray, labels: np.ndarray, thresholds=None) -> list[dict]:
    """For each threshold: share of cases kept (coverage) and accuracy on those kept."""
    probs = np.asarray(probs); labels = np.asarray(labels, dtype=int)
    thresholds = np.linspace(0.3, 0.95, 14) if thresholds is None else thresholds
    conf = probs.max(axis=1); correct = probs.argmax(axis=1) == labels
    rows = []
    for t in thresholds:
        keep = conf >= t
        rows.append({"threshold": round(float(t), 3), "coverage": float(keep.mean()),
                     "accuracy_on_kept": float(correct[keep].mean()) if keep.any() else float("nan")})
    return rows


def save_temperature(path: str | Path, temperature: float, **extra) -> None:
    Path(path).write_text(json.dumps({"temperature": float(temperature), **extra}, indent=2))


def load_temperature(path: str | Path) -> float:
    return float(json.loads(Path(path).read_text())["temperature"])
