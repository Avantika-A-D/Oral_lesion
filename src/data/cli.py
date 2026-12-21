"""Phase 1 entry point.

  python -m src.data.cli inspect   # look at raw folders before ingesting
  python -m src.data.cli run       # ingest -> validate -> split -> audit
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from src.config import load_config
from .ingest import ingest_all, list_images
from .validate import validate_manifest
from .split import make_split, missing_classes
from .audit import audit
from .grouping import assign_groups, evaluate_grouping


def cmd_inspect(cfg):
    for name, d in cfg["datasets"].items():
        root = Path(d["root"])
        print(f"\n=== {name}  ({root}) ===")
        if not root.exists():
            print("  MISSING"); continue
        dirs = sorted({str(p.relative_to(root).parent) for p in root.rglob("*") if p.is_file()})
        print(f"  folders ({len(dirs)}):", *dirs[:25], sep="\n    ")
        imgs = list_images(root, cfg["validation"]["allowed_ext"], d.get("exclude_dir_keywords", []))
        print(f"  usable images: {len(imgs)}; first 8 names:", [p.name for p in imgs[:8]])
        for csv in sorted(root.rglob("*.csv"))[:3]:
            df = pd.read_csv(csv)
            print(f"  CSV {csv.name}: shape={df.shape}\n  columns={list(df.columns)}\n{df.head(3).to_string()}")


def cmd_run(cfg):
    mdir = Path(cfg["paths"]["manifests"]); mdir.mkdir(parents=True, exist_ok=True)
    raw = ingest_all(cfg);                    raw.to_csv(mdir / "manifest_raw.csv", index=False)
    good, bad = validate_manifest(raw, cfg);  good.to_csv(mdir / "manifest_valid.csv", index=False)
    bad.to_csv(mdir / "rejects.csv", index=False)
    good = assign_groups(good, cfg);          good.to_csv(mdir / "manifest_grouped.csv", index=False)
    split = make_split(good, cfg);            split.to_csv(mdir / "split_manifest.csv", index=False)
    rep = audit(split, bad, cfg, cfg["paths"]["reports"])
    print(f"\nimages={rep['n_images']} patients={rep['n_patients']} rejected={rep['n_rejected']}")
    print(pd.crosstab(split["label"], split["split"]).reindex(cfg["classes"]).to_string())
    print("\nFLAGS:"); [print(" -", f) for f in rep["flags"]]
    miss = missing_classes(split, cfg["classes"])
    if miss:
        print("\nWARNING classes missing from splits:", miss)


def cmd_eval_grouping(cfg):
    """Validate the clustering heuristic on NDB-UFES, where real patient ids exist."""
    mdir = Path(cfg["paths"]["manifests"])
    df = pd.read_csv(mdir / "manifest_valid.csv")
    df = df[df["group_quality"] == "real"].reset_index(drop=True)
    print(f"evaluating on {len(df)} images / {df['patient_id'].nunique()} real patients")
    res = evaluate_grouping(df, cfg)
    print(res.to_string(index=False))
    Path(cfg["paths"]["reports"]).mkdir(parents=True, exist_ok=True)
    res.to_csv(Path(cfg["paths"]["reports"]) / "grouping_eval.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["inspect", "run", "eval-grouping"])
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"inspect": cmd_inspect, "run": cmd_run, "eval-grouping": cmd_eval_grouping}[a.command](cfg)


if __name__ == "__main__":
    main()
