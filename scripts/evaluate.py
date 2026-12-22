"""Evaluate a trained run on a held-out split and write every table/figure for the paper.

    python scripts/evaluate.py --run artifacts/run_001 --manifest data/manifests/split_manifest.csv
Outputs -> reports/results/<run name>/  (RESULTS_SUMMARY.md, metrics.json, *.csv, *.png)
Use the TEST split once, for final numbers. Temperature and review threshold come from validation only.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import keras

from src.models.train import predict_logits
from src.models.confidence import softmax, load_temperature
from src.preprocessing.pipeline import build_dataset, read_manifest_split
from src.preprocessing.tiling import aggregate_patch_predictions
from src.eval.report import build_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--no-gradcam", action="store_true")
    a = ap.parse_args()

    run = Path(a.run); snap = json.loads((run / "config_snapshot.json").read_text())
    pre, tcfg = snap["preprocess"], snap["train"]; classes = list(tcfg["classes"])
    manifest = a.manifest or pre.get("manifest")
    out = Path(a.out or Path("reports/results") / run.name / a.split)

    model = keras.models.load_model(run / "best.keras", compile=False)
    T = load_temperature(run / "temperature.json")
    rows = read_manifest_split(manifest, split=a.split, classes=classes)

    ds = build_dataset(manifest, split=a.split, config=pre, return_ids=True)
    logits, _, tile_ids = predict_logits(model, ds)
    tile_ids = np.array(tile_ids)
    ids = rows["image_id"].astype(str).tolist()
    agg = lambda temp: aggregate_patch_predictions(tile_ids, softmax(logits, temp), method="mean")  # mean of tile probs
    raw, cal = agg(1.0), agg(T)
    probs_raw = np.stack([raw[i] for i in ids]); probs_cal = np.stack([cal[i] for i in ids])
    y = rows["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups = rows["patient_id"].astype(str).to_numpy() if "patient_id" in rows else np.array(ids)
    sources = rows["source_dataset"].astype(str).to_numpy() if "source_dataset" in rows else np.array(["all"] * len(rows))

    full = pd.read_csv(manifest)
    counts = pd.crosstab(full["label"], full["split"]).reindex(classes).fillna(0).astype(int)
    counts["total"] = counts.sum(axis=1)

    res = build_report(y=y, probs_raw=probs_raw, probs_cal=probs_cal, groups=groups, sources=sources, ids=ids,
                       classes=classes, out_dir=out, temperature=T,
                       review_threshold=float(tcfg["review"]["default_threshold"]), n_boot=a.bootstrap,
                       seed=int(tcfg["seed"]), split_counts=counts)

    if not a.no_gradcam:
        if pre["tiling"]["enabled"]:
            print("Grad-CAM figure skipped: tiling is enabled (heatmaps are made on whole resized images).")
        else:
            from src.eval.gradcam_figure import make_figure
            pred_df = pd.read_csv(out / "predictions.csv")
            make_figure(model, pred_df, dict(zip(rows["image_id"].astype(str), rows["path"])), pre, classes,
                        out / "gradcam_examples.png")
    print(json.dumps({"overall": res["overall"], "calibration": res["calibration"], "review": res["review"]}, indent=2))
    print("\nWrote:", out)


if __name__ == "__main__":
    main()
