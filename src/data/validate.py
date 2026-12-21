"""File-level validation. Produces a clean manifest + a reject log."""
from __future__ import annotations
import hashlib
from pathlib import Path
import pandas as pd
from PIL import Image

from .schema import VALIDATED_EXTRA


def _sha256(path: Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def validate_manifest(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    min_side = cfg["validation"]["min_side_px"]
    classes = set(cfg["classes"])
    good, bad = [], []
    for rec in df.to_dict("records"):
        reason = None
        p = Path(rec["path"])
        if rec["label"] not in classes:
            reason = f"label_not_allowed:{rec['label']}"
        elif not rec.get("patient_id") or pd.isna(rec["patient_id"]):
            reason = "missing_patient_id"
        elif not p.exists():
            reason = "file_missing"
        else:
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:   # verify() invalidates the handle
                    w, h = im.size
                    mode = im.mode
                if min(w, h) < min_side:
                    reason = f"too_small:{w}x{h}"
                elif mode not in ("RGB", "RGBA", "L", "P"):
                    reason = f"unsupported_mode:{mode}"
                else:
                    rec.update(width=w, height=h, mode=mode, sha256=_sha256(p))
            except Exception as e:  # corrupted/unreadable
                reason = f"unreadable:{type(e).__name__}"
        if reason:
            bad.append({**rec, "reject_reason": reason})
        else:
            good.append(rec)

    good_df = pd.DataFrame(good)
    bad_df = pd.DataFrame(bad)
    if not good_df.empty:
        # Identical bytes with DIFFERENT labels: the true label is unknowable, so reject
        # EVERY copy (keeping one would silently choose a label).
        conflict = good_df.groupby("sha256")["label"].transform("nunique") > 1
        if conflict.any():
            c = good_df[conflict].copy()
            c["reject_reason"] = "label_conflict_duplicate"
            bad_df = pd.concat([bad_df, c], ignore_index=True)
            good_df = good_df[~conflict].reset_index(drop=True)
        # Exact duplicates with the SAME label: keep first, log the rest.
        dup = good_df.duplicated("sha256", keep="first")
        if dup.any():
            d = good_df[dup].copy()
            d["reject_reason"] = "exact_duplicate"
            bad_df = pd.concat([bad_df, d], ignore_index=True)
            good_df = good_df[~dup].reset_index(drop=True)
    return good_df, bad_df
