"""Grad-CAM example figure for the paper: per class, the most confident correct case and the most
confident error (or second-best correct case if there are no errors)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from PIL import Image

from src.explain.gradcam import compute_gradcam, overlay_heatmap, to_uint8
from src.preprocessing.pipeline import _preprocess_patch


def pick_examples(pred_df: pd.DataFrame, classes: list[str], per_class_wrong: int = 1) -> list[dict]:
    chosen = []
    for c in classes:
        sub = pred_df[pred_df["true"] == c]
        ok = sub[sub["pred"] == c].sort_values("confidence", ascending=False)
        bad = sub[sub["pred"] != c].sort_values("confidence", ascending=False)
        if len(ok): chosen.append(ok.iloc[0].to_dict())
        extra = bad.head(per_class_wrong) if len(bad) else ok.iloc[1:2]
        chosen += [r.to_dict() for _, r in extra.iterrows()]
    return chosen


def make_figure(model, pred_df, path_by_id: dict, pre_cfg: dict, classes: list[str], out_path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ex = pick_examples(pred_df, classes)
    size = tuple(int(v) for v in pre_cfg["image_size"])
    fig, axes = plt.subplots(2, len(ex), figsize=(2.3 * len(ex), 5.2), squeeze=False)
    for j, e in enumerate(ex):
        with Image.open(path_by_id[e["image_id"]]) as im:
            rgb = np.asarray(im.convert("RGB"))
        x = np.clip(np.rint(_preprocess_patch(rgb, size, pre_cfg, pre_cfg["stain"])), 0, 255).astype(np.float32)
        if pre_cfg["normalization"] == "zero_one":
            x = x / 255.0
        cam, _, _ = compute_gradcam(model, x, class_index=classes.index(e["pred"]))
        base = to_uint8(x, pre_cfg["normalization"])
        axes[0, j].imshow(base); axes[1, j].imshow(overlay_heatmap(base, cam))
        axes[0, j].set_title(f"True: {e['true']}\nPred: {e['pred']} ({e['confidence']:.2f})", fontsize=8,
                             color="black" if e["true"] == e["pred"] else "crimson")
        for a in (axes[0, j], axes[1, j]): a.axis("off")
    axes[0, 0].text(-0.08, 0.5, "Input", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.08, 0.5, "Grad-CAM", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)
    return ex
