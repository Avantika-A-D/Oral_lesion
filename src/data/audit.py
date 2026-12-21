"""Dataset audit: counts and known-risk flags, written to reports/."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd


def audit(df: pd.DataFrame, rejects: pd.DataFrame, cfg: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    classes = cfg["classes"]

    cls_split = pd.crosstab(df["label"], df["split"]).reindex(classes).fillna(0).astype(int)
    cls_source = pd.crosstab(df["label"], df["source_dataset"]).reindex(classes).fillna(0).astype(int)
    per_patient = df.groupby("patient_id").size()
    proxy_frac = float((df["group_quality"] == "per_image_proxy").mean())
    cluster_frac = float((df["group_quality"] == "approx_cluster").mean())

    flags = []
    # Shortcut risk: a class that comes from only one source can be "learned" via stain/scanner.
    for c in classes:
        srcs = df.loc[df["label"] == c, "source_dataset"].nunique()
        if srcs == 1:
            flags.append(f"SOURCE_SHORTCUT_RISK: class '{c}' comes from a single source dataset")
    if proxy_frac > 0:
        flags.append(f"PATIENT_ID_PROXY: {proxy_frac:.0%} of images have no real patient id "
                     f"(each image treated as its own group) -> possible same-patient leakage")
    if cluster_frac > 0:
        flags.append(f"GROUPS_APPROXIMATE: {cluster_frac:.0%} of images grouped by sequence/visual clusters "
                     f"clusters (heuristic, not real patient ids) -> leakage protection UNVERIFIED (see eval-grouping)")
    for sp in ("train", "val", "test"):
        n = int((df["split"] == sp).sum())
        flags.append(f"{sp}: {n} images ({n/len(df):.1%})")

    report = {
        "n_images": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "n_rejected": int(len(rejects)),
        "reject_reasons": rejects["reject_reason"].value_counts().to_dict() if len(rejects) else {},
        "group_quality_counts": df["group_quality"].value_counts().to_dict(),
        "largest_group": int(per_patient.max()),
        "images_per_patient": {"min": int(per_patient.min()), "median": float(per_patient.median()),
                               "max": int(per_patient.max())},
        "class_x_split": cls_split.to_dict(),
        "class_x_source": cls_source.to_dict(),
        "modality_counts": df["modality"].value_counts().to_dict(),
        "flags": flags,
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    cls_split.to_csv(out / "class_by_split.csv")
    cls_source.to_csv(out / "class_by_source.csv")
    return report
