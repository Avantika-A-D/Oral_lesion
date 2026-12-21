"""Approximate patient grouping for images that have no patient id (Rahman).

Evidence (scripts/check_sequence.py): consecutive file numbers in Rahman are visually much
closer than random pairs, so numbering tracks acquisition order (patient/slide/session).
Method "sequence_cluster": within each (source, label, magnification) stratum, sort images
by file number and run CONTIGUITY-CONSTRAINED Ward clustering on cheap visual features.
Clusters are therefore runs of consecutive images whose boundaries fall where appearance
changes most. Each cluster is used as the split group.

This is a heuristic, not ground truth. Larger clusters are safer against leakage.
Fallback method "visual" ignores numbering (weak: see eval-grouping).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering

GROUPED = "approx_cluster"


def image_features(path: str, thumb_weight: float = 0.5) -> np.ndarray:
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("RGB", (256, 192))          # fast decode at reduced size
        im = im.convert("RGB").resize((64, 48), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    q = np.clip((a * 8).astype(int), 0, 7)       # 8 bins per channel
    idx = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    h = np.bincount(idx.ravel(), minlength=512).astype(np.float32)
    h = np.sqrt(h / h.sum())                     # Hellinger-style, unit L2 norm
    g = np.asarray(im.convert("L").resize((16, 12), Image.BILINEAR), dtype=np.float32) / 255.0
    g = (g - g.mean()) / (g.std() + 1e-6)
    g = g.ravel() / np.sqrt(g.size)              # unit L2 norm
    return np.concatenate([h, thumb_weight * g])


def file_numbers(image_ids: pd.Series) -> pd.Series:
    """Trailing integer of the image id (e.g. 'Normal_100x_7' -> 7); NaN if absent."""
    return pd.to_numeric(image_ids.str.extract(r"(\d+)$")[0], errors="coerce")


def _cluster_visual(feats: np.ndarray, k: int) -> np.ndarray:
    n = len(feats)
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=int)
    return AgglomerativeClustering(n_clusters=min(k, n), linkage="ward").fit_predict(feats)


def _cluster_sequence(feats_sorted: np.ndarray, k: int) -> np.ndarray:
    """feats_sorted must already be in file-number order. Returns contiguous segments."""
    n = len(feats_sorted)
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=int)
    chain = sparse.diags([np.ones(n - 1), np.ones(n - 1)], [-1, 1], format="csr")
    return AgglomerativeClustering(n_clusters=min(k, n), linkage="ward", connectivity=chain).fit_predict(feats_sorted)


def assign_groups(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Replace per-image proxy patient ids with cluster ids (Rahman only)."""
    gcfg = cfg.get("grouping", {})
    if not gcfg.get("enabled", False):
        return df
    ipg = gcfg.get("images_per_group", 10)
    tw = gcfg.get("thumb_weight", 0.5)
    method = gcfg.get("method", "sequence_cluster")
    out = df.copy()
    todo = out["group_quality"] == "per_image_proxy"
    for (src, label, mag), sub in out[todo].groupby(["source_dataset", "label", "magnification"]):
        nums = file_numbers(sub["image_id"])
        use_seq = method == "sequence_cluster" and nums.notna().all()
        if use_seq:
            sub = sub.loc[nums.sort_values(kind="stable").index]
        feats = np.stack([image_features(p, tw) for p in sub["path"]])
        k = max(1, round(len(sub) / ipg))
        cl = _cluster_sequence(feats, k) if use_seq else _cluster_visual(feats, k)
        out.loc[sub.index, "patient_id"] = [f"{src}__cl_{label}_{mag}_{c:03d}" for c in cl]
        out.loc[sub.index, "group_quality"] = GROUPED
    return out


def evaluate_grouping(df: pd.DataFrame, cfg: dict, ipg_values=(4, 8, 12, 16)) -> pd.DataFrame:
    """On data with REAL patient ids (NDB-UFES): how often do same-patient images share a cluster?

    'visual' ignores file order. 'sequence' uses file-number order, which on NDB-UFES follows
    its public_id order (an optimistic best case: Rahman's numbering is only known to be
    visually coherent, not to follow patients exactly)."""
    tw = cfg.get("grouping", {}).get("thumb_weight", 0.5)
    feats = np.stack([image_features(p, tw) for p in df["path"]])
    labels = df["label"].to_numpy()
    pats = df["patient_id"].to_numpy()
    nums = file_numbers(df["image_id"]).to_numpy() if "image_id" in df.columns else np.full(len(df), np.nan)
    has_seq = not np.isnan(nums).any()
    rng = np.random.default_rng(cfg["project"]["seed"])

    def assign(ipg, seq):
        cl = np.zeros(len(df), dtype=int); base = 0
        for lab in np.unique(labels):
            idx = np.where(labels == lab)[0]
            if seq:
                idx = idx[np.argsort(nums[idx], kind="stable")]
            k = max(1, round(len(idx) / ipg))
            c = _cluster_sequence(feats[idx], k) if seq else _cluster_visual(feats[idx], k)
            cl[idx] = c + base; base += c.max() + 1
        return cl

    def recall(a):
        same = tot = 0
        for p in np.unique(pats):
            ix = np.where(pats == p)[0]
            for i in range(len(ix)):
                for j in range(i + 1, len(ix)):
                    tot += 1; same += a[ix[i]] == a[ix[j]]
        return same / tot if tot else float("nan")

    rows = []
    for ipg in ipg_values:
        vis = assign(ipg, False)
        rnd = np.zeros(len(df), dtype=int)           # random baseline, same cluster sizes
        for lab in np.unique(labels):
            m = np.where(labels == lab)[0]; rnd[m] = rng.permutation(vis[m])
        row = {"images_per_group": ipg, "n_clusters": int(vis.max() + 1),
               "largest_cluster": int(np.bincount(vis).max()),
               "visual_recall": round(recall(vis), 3), "random_baseline": round(recall(rnd), 3)}
        if has_seq:
            sq = assign(ipg, True)
            row["sequence_recall"] = round(recall(sq), 3)
            row["seq_largest_cluster"] = int(np.bincount(sq).max())
        rows.append(row)
    return pd.DataFrame(rows)
