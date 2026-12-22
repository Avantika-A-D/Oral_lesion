"""Turn predictions into paper-ready tables and figures."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .metrics import compute_metrics, flat_metrics, group_bootstrap_ci
from src.models.confidence import expected_calibration_error, coverage_accuracy, confidence


def _plt():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion(cm, classes, path):
    plt = _plt(); cm = np.asarray(cm); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, data, title, fmt in ((ax[0], cm, "Confusion matrix (counts)", "d"), (ax[1], norm, "Row-normalised (recall)", ".2f")):
        a.imshow(data, cmap="Blues", vmin=0, vmax=data.max() if data.max() > 0 else 1)
        a.set_xticks(range(len(classes))); a.set_yticks(range(len(classes)))
        a.set_xticklabels(classes, rotation=30, ha="right"); a.set_yticklabels(classes)
        a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(title)
        for i in range(len(classes)):
            for j in range(len(classes)):
                a.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                       color="white" if data[i, j] > data.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_roc(y, probs, classes, aucs, path):
    plt = _plt(); fig, a = plt.subplots(figsize=(5.6, 5))
    for i, c in enumerate(classes):
        pos = np.asarray(y) == i
        if pos.any() and (~pos).any():
            fpr, tpr, _ = roc_curve(pos, probs[:, i]); a.plot(fpr, tpr, label=f"{c} (AUC {aucs[c]:.3f})")
    a.plot([0, 1], [0, 1], "k--", lw=0.8); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
    a.set_title("One-vs-rest ROC curves"); a.legend(loc="lower right"); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_reliability(y, probs_raw, probs_cal, path, n_bins=10):
    plt = _plt(); fig, a = plt.subplots(figsize=(5.2, 5)); edges = np.linspace(0, 1, n_bins + 1)
    for probs, label in ((probs_raw, "before temperature scaling"), (probs_cal, "after temperature scaling")):
        conf = probs.max(1); ok = (probs.argmax(1) == y).astype(float); xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any(): xs.append(conf[m].mean()); ys.append(ok[m].mean())
        a.plot(xs, ys, "o-", label=label)
    a.plot([0, 1], [0, 1], "k--", lw=0.8); a.set_xlabel("Confidence"); a.set_ylabel("Accuracy")
    a.set_title("Reliability diagram"); a.legend(); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def build_report(*, y, probs_raw, probs_cal, groups, sources, ids, classes, out_dir, temperature,
                 review_threshold=0.70, n_boot=1000, seed=0, split_counts: pd.DataFrame | None = None) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y, int); sources = np.asarray(sources)
    m = compute_metrics(y, probs_cal, classes)
    ci = group_bootstrap_ci(y, probs_cal, groups, classes, n_boot=n_boot, seed=seed)
    flat = flat_metrics(m)

    # per-class table with CIs
    rows = []
    for c, d in m["per_class"].items():
        row = {"class": c, "support": d["support"]}
        for key in ("precision", "recall", "specificity", "f1", "auc"):
            v = np.nan if d[key] is None else d[key]; lo, hi = ci[f"{c}/{key}"]
            row[key] = v; row[key + "_ci95"] = f"[{lo:.3f}, {hi:.3f}]"
        rows.append(row)
    pc = pd.DataFrame(rows); pc.to_csv(out / "per_class_metrics.csv", index=False)
    overall = pd.DataFrame([{"metric": k, "value": flat[k], "ci95_low": ci[k][0], "ci95_high": ci[k][1]}
                            for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
                                      "macro_specificity", "macro_f1", "weighted_f1", "macro_auc")])
    overall.to_csv(out / "overall_metrics.csv", index=False)
    pd.DataFrame(m["confusion_matrix"], index=classes, columns=classes).to_csv(out / "confusion_matrix.csv")

    # per source dataset (classes present in that source only)
    src_rows = []
    for s in np.unique(sources):
        mask = sources == s; ms = compute_metrics(y[mask], probs_cal[mask], classes)
        r = {"source": s, "n_images": int(mask.sum()), "accuracy": ms["accuracy"], "macro_f1_present_classes": ms["macro_f1"]}
        for c, d in ms["per_class"].items():
            if d["support"] > 0: r[f"recall_{c}(n={d['support']})"] = d["recall"]
        src_rows.append(r)
    pd.DataFrame(src_rows).to_csv(out / "per_source_metrics.csv", index=False)

    # calibration + review flag
    nb = 15
    cal = {"temperature": temperature, "ece_before": expected_calibration_error(probs_raw, y, nb),
           "ece_after": expected_calibration_error(probs_cal, y, nb)}
    conf = confidence(probs_cal); flagged = conf < review_threshold; correct = probs_cal.argmax(1) == y
    review = {"threshold": review_threshold, "flagged_fraction": float(flagged.mean()),
              "accuracy_flagged": float(correct[flagged].mean()) if flagged.any() else None,
              "accuracy_not_flagged": float(correct[~flagged].mean()) if (~flagged).any() else None,
              "mean_confidence_correct": float(conf[correct].mean()) if correct.any() else None,
              "mean_confidence_wrong": float(conf[~correct].mean()) if (~correct).any() else None}
    pd.DataFrame(coverage_accuracy(probs_cal, y)).to_csv(out / "coverage_accuracy.csv", index=False)

    pred = probs_cal.argmax(1)
    pd.DataFrame({"image_id": ids, "source": sources, "group": groups, "true": [classes[i] for i in y],
                  "pred": [classes[i] for i in pred], "confidence": conf, "review_flag": flagged,
                  **{f"p_{c}": probs_cal[:, i] for i, c in enumerate(classes)}}).to_csv(out / "predictions.csv", index=False)

    plot_confusion(m["confusion_matrix"], classes, out / "confusion_matrix.png")
    plot_roc(y, probs_cal, classes, {c: (d["auc"] or 0.0) for c, d in m["per_class"].items()}, out / "roc_curves.png")
    plot_reliability(y, probs_raw, probs_cal, out / "reliability.png")

    result = {"overall": {k: flat[k] for k in overall["metric"]}, "ci95": {k: ci[k] for k in overall["metric"]},
              "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"], "classes": classes,
              "calibration": cal, "review": review, "n_images": m["n"], "n_groups": int(len(np.unique(groups))),
              "bootstrap": {"n_boot": n_boot, "unit": "group (patient / visual cluster)"}}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    md = [f"# Results ({m['n']} images, {result['n_groups']} groups)\n", "## Overall\n",
          "| Metric | Value | 95% CI |\n|---|---|---|"]
    for k in overall["metric"]:
        md.append(f"| {k} | {flat[k]:.3f} | [{ci[k][0]:.3f}, {ci[k][1]:.3f}] |")
    md += ["\n## Per class\n", "| Class | n | Precision | Recall (sens.) | Specificity | F1 | AUC |", "|---|---|---|---|---|---|---|"]
    for _, r in pc.iterrows():
        md.append(f"| {r['class']} | {r['support']} | {r['precision']:.3f} | {r['recall']:.3f} {r['recall_ci95']} | "
                  f"{r['specificity']:.3f} | {r['f1']:.3f} | {r['auc']:.3f} |")
    md += ["\n## Calibration and review flag\n", f"- Temperature (fit on validation): {temperature:.3f}",
           f"- ECE before / after: {cal['ece_before']:.3f} / {cal['ece_after']:.3f}",
           f"- Cases flagged for specialist review (confidence < {review_threshold}): {review['flagged_fraction']:.1%}",
           f"- Accuracy flagged vs not flagged: {review['accuracy_flagged']} vs {review['accuracy_not_flagged']}"]
    if split_counts is not None:
        md += ["\n## Dataset split (images)\n", "```", split_counts.to_string(), "```"]
    (out / "RESULTS_SUMMARY.md").write_text("\n".join(md))
    return result
