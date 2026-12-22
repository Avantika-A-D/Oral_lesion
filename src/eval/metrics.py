"""Paper metrics: accuracy, precision, recall(sensitivity), specificity, F1, ROC-AUC, confusion matrix,
plus patient/group-level bootstrap confidence intervals (needed: minority test classes are tiny)."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score


def confusion_matrix_k(y, pred, k: int) -> np.ndarray:
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)   # rows = true, cols = predicted


def class_stats(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; tn = cm.sum() - tp - fp - fn
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
    precision, recall, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    f1 = div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "specificity": spec, "f1": f1, "support": cm.sum(1)}


def auc_ovr(y, probs, k: int) -> np.ndarray:
    y = np.asarray(y, int); out = np.full(k, np.nan)
    for c in range(k):
        pos = y == c
        if pos.any() and (~pos).any():
            out[c] = roc_auc_score(pos, probs[:, c])
    return out


def compute_metrics(y, probs, classes: list[str]) -> dict:
    y = np.asarray(y, int); probs = np.asarray(probs, float); k = len(classes)
    pred = probs.argmax(1)
    cm = confusion_matrix_k(y, pred, k); st = class_stats(cm); auc = auc_ovr(y, probs, k)
    present = st["support"] > 0
    mean = lambda v: float(np.nanmean(np.asarray(v)[present])) if present.any() else float("nan")
    w = st["support"] / max(st["support"].sum(), 1)
    return {
        "n": int(len(y)), "accuracy": float((pred == y).mean()),
        "balanced_accuracy": mean(st["recall"]), "macro_precision": mean(st["precision"]),
        "macro_recall": mean(st["recall"]), "macro_specificity": mean(st["specificity"]),
        "macro_f1": mean(st["f1"]), "weighted_f1": float((st["f1"] * w).sum()), "macro_auc": mean(auc),
        "per_class": {c: {"precision": float(st["precision"][i]), "recall": float(st["recall"][i]),
                          "specificity": float(st["specificity"][i]), "f1": float(st["f1"][i]),
                          "auc": float(auc[i]) if not np.isnan(auc[i]) else None, "support": int(st["support"][i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
    }


def flat_metrics(m: dict) -> dict[str, float]:
    f = {k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                           "macro_specificity", "macro_f1", "weighted_f1", "macro_auc")}
    for c, d in m["per_class"].items():
        for key in ("precision", "recall", "specificity", "f1", "auc"):
            f[f"{c}/{key}"] = float("nan") if d[key] is None else d[key]
    return f


def group_bootstrap_ci(y, probs, groups, classes, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Resample whole groups (patients / visual clusters) with replacement; percentile CI per metric."""
    y = np.asarray(y, int); probs = np.asarray(probs, float); groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    rng = np.random.default_rng(seed); draws = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        draws.append(flat_metrics(compute_metrics(y[idx], probs[idx], classes)))
    out = {}
    for key in draws[0]:
        vals = np.array([d[key] for d in draws], float)
        vals = vals[~np.isnan(vals)]
        out[key] = (float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))) \
            if len(vals) > 10 else (float("nan"), float("nan"))
    return out
