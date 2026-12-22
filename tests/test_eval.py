import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from src.eval.metrics import compute_metrics, group_bootstrap_ci, confusion_matrix_k, flat_metrics
from src.eval.report import build_report

CLASSES = ["Normal", "OPMD", "Dysplasia", "OSCC"]


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    logits = rng.normal(0, 1, (n, 4)); logits[np.arange(n), y] += 2.0
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, p


def test_metrics_match_sklearn_and_known_confusion():
    y, p = _data(); m = compute_metrics(y, p, CLASSES); pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert m["macro_f1"] == pytest.approx(f1.mean()) and m["macro_recall"] == pytest.approx(rc.mean())
    assert m["macro_precision"] == pytest.approx(pr.mean())
    for i, c in enumerate(CLASSES):
        assert m["per_class"][c]["auc"] == pytest.approx(roc_auc_score(y == i, p[:, i]))
    cm = np.array(m["confusion_matrix"]); assert cm.sum() == len(y) and (np.diag(cm).sum() / cm.sum()) == pytest.approx(m["accuracy"])


def test_specificity_by_hand():
    y = np.array([0, 0, 0, 1, 1, 1]); pred = np.array([0, 0, 1, 1, 1, 0])
    p = np.eye(2)[pred]; m = compute_metrics(y, p, ["a", "b"])
    assert m["per_class"]["a"]["specificity"] == pytest.approx(2 / 3)    # TN=2 (b predicted b), FP=1
    assert m["per_class"]["a"]["recall"] == pytest.approx(2 / 3)
    assert m["per_class"]["b"]["precision"] == pytest.approx(2 / 3)


def test_missing_class_does_not_break_macro():
    y = np.array([0, 0, 1, 1]); p = np.tile([0.7, 0.1, 0.1, 0.1], (4, 1))
    m = compute_metrics(y, p, CLASSES)
    assert m["per_class"]["OSCC"]["support"] == 0 and np.isfinite(m["macro_f1"]) and m["per_class"]["OSCC"]["auc"] is None


def test_group_bootstrap_ci_brackets_point_estimate_and_resamples_groups():
    y, p = _data(400, 1); groups = np.repeat(np.arange(100), 4)
    ci = group_bootstrap_ci(y, p, groups, CLASSES, n_boot=200, seed=0)
    pt = flat_metrics(compute_metrics(y, p, CLASSES))
    assert ci["accuracy"][0] <= pt["accuracy"] <= ci["accuracy"][1] and ci["macro_f1"][0] < ci["macro_f1"][1]
    # When errors cluster inside groups (some patients all right, some all wrong), a group bootstrap
    # must give a wider interval than treating the same cases as independent.
    correct = p.argmax(1) == y; order = np.argsort(correct, kind="stable")
    aligned = np.empty(len(y), int); aligned[order] = np.arange(len(y)) // 40            # 10 groups sorted by correctness
    shuffled = np.random.default_rng(0).permutation(aligned)                              # same sizes, errors spread evenly
    w = lambda g: np.subtract(*group_bootstrap_ci(y, p, g, CLASSES, n_boot=200, seed=0)["accuracy"][::-1])
    assert w(aligned) > 2 * w(shuffled)


def test_build_report_writes_everything(tmp_path):
    y, p = _data(200, 2); n = len(y)
    raw = p; cal = p ** 0.8 / (p ** 0.8).sum(1, keepdims=True)
    res = build_report(y=y, probs_raw=raw, probs_cal=cal, groups=np.repeat(np.arange(50), 4),
                       sources=np.where(np.arange(n) % 2, "ndb_ufes", "rahman_oral_histo"), ids=[f"i{i}" for i in range(n)],
                       classes=CLASSES, out_dir=tmp_path, temperature=1.25, n_boot=50,
                       split_counts=pd.DataFrame({"train": [1] * 4, "val": [1] * 4, "test": [1] * 4}, index=CLASSES))
    for f in ["metrics.json", "RESULTS_SUMMARY.md", "per_class_metrics.csv", "overall_metrics.csv", "confusion_matrix.csv",
              "confusion_matrix.png", "roc_curves.png", "reliability.png", "per_source_metrics.csv",
              "coverage_accuracy.csv", "predictions.csv"]:
        assert (tmp_path / f).exists(), f
    j = json.loads((tmp_path / "metrics.json").read_text())
    assert set(j["overall"]) >= {"accuracy", "macro_f1", "macro_auc"} and j["calibration"]["temperature"] == 1.25
    assert len(pd.read_csv(tmp_path / "predictions.csv")) == 200
    assert "Recall (sens.)" in (tmp_path / "RESULTS_SUMMARY.md").read_text()
