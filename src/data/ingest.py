"""Build a raw manifest from downloaded datasets.

Two adapters (NDB-UFES, Rahman oral histopathology). The real folder layouts could
not be inspected when this was written, so adapters are config-driven and fail
loudly (listing what they saw) rather than guessing silently.
Run `python -m src.data.cli inspect` first and check the output.
"""
from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

from .schema import MANIFEST_COLUMNS


class IngestError(RuntimeError):
    pass


def list_images(root: Path, allowed_ext, exclude_kw=()) -> list[Path]:
    exts = {e.lower() for e in allowed_ext}
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel_parts = [x.lower() for x in p.relative_to(root).parts[:-1]]
        if any(k.lower() in part for part in rel_parts for k in exclude_kw):
            continue
        out.append(p)
    return out


def map_label(text: str, rules: list[dict]) -> str | None:
    t = str(text).lower()
    for r in rules:
        if re.search(r["pattern"], t):
            return r["cls"]
    return None


def resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def detect_magnification(path: Path) -> str:
    s = str(path).lower()
    for m in ("100x", "400x"):
        if m in s:
            return m
    return "unknown"


def _patient(stem: str, regex: str | None) -> str | None:
    if not regex:
        return None
    m = re.search(regex, stem)
    return m.group("pid") if m else None


def _row(source, root: Path, p: Path, pid, label, modality, mag):
    rel = p.relative_to(root).with_suffix("")
    proxy = pid is None
    pid = pid if pid is not None else f"img_{rel.as_posix()}"
    return {
        "image_id": f"{source}__{rel.as_posix()}",
        "path": str(p),
        "patient_id": f"{source}__{pid}",
        "group_quality": "per_image_proxy" if proxy else "real",
        "label": label,
        "modality": modality,
        "source_dataset": source,
        "magnification": mag,
    }


def ingest_dataset(name: str, dcfg: dict, cfg: dict) -> pd.DataFrame:
    root = Path(dcfg["root"])
    if not root.exists():
        raise IngestError(f"[{name}] root not found: {root}")
    imgs = list_images(root, cfg["validation"]["allowed_ext"], dcfg.get("exclude_dir_keywords", []))
    if not imgs:
        raise IngestError(f"[{name}] no images under {root}")

    rules = cfg["label_rules"]
    classes = set(cfg["classes"])
    cols = dcfg.get("cols")
    meta = None
    if cols:  # NDB-UFES style: try metadata CSV
        csv = dcfg.get("metadata_csv")
        csv_path = Path(csv) if csv else next(iter(sorted(root.rglob("*.csv"))), None)
        if csv_path and csv_path.exists():
            meta = pd.read_csv(csv_path)
            print(f"[{name}] metadata CSV: {csv_path} columns={list(meta.columns)}")

    meta_lookup: dict[str, dict] = {}
    if meta is not None:
        c_img = resolve_column(meta, cols["image"])
        c_lab = resolve_column(meta, cols["label"])
        c_pat = resolve_column(meta, cols["patient"])
        if c_img is None or c_lab is None:
            raise IngestError(
                f"[{name}] could not find image/label columns in CSV. Columns: {list(meta.columns)}. "
                f"Edit datasets.{name}.cols in configs/default.yaml.")
        for _, r in meta.iterrows():
            key = Path(str(r[c_img])).stem.lower()
            meta_lookup[key] = {"label": r[c_lab], "patient": (str(r[c_pat]) if c_pat and pd.notna(r[c_pat]) else None)}

    rows, unmatched = [], {}
    for p in imgs:
        key = p.stem.lower()
        info = meta_lookup.get(key)
        label_text = info["label"] if info else None
        pid = info["patient"] if info else None
        if label_text is None:  # fallback: folder/file names
            label_text = "/".join(p.relative_to(root).parts)
        label = map_label(label_text, rules)
        if label is None or label not in classes:
            unmatched[str(label_text)] = unmatched.get(str(label_text), 0) + 1
            continue
        if pid is None:
            pid = _patient(p.stem, dcfg.get("patient_regex"))
        rows.append(_row(name, root, p, pid, label, dcfg["modality"], detect_magnification(p)))

    if unmatched:
        sample = dict(list(unmatched.items())[:10])
        print(f"[{name}] WARNING: {sum(unmatched.values())} images had unmappable labels. Examples: {sample}")
    if not rows:
        raise IngestError(f"[{name}] zero images mapped to a class; update label_rules or cols.")
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def ingest_all(cfg: dict) -> pd.DataFrame:
    frames = []
    for name, dcfg in cfg["datasets"].items():
        if not dcfg.get("enabled", True):
            continue
        frames.append(ingest_dataset(name, dcfg, cfg))
    df = pd.concat(frames, ignore_index=True)
    if df["image_id"].duplicated().any():
        raise IngestError("duplicate image_id values in manifest")
    return df
