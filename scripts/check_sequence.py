"""Does consecutive file numbering in Rahman track visual similarity (a hint of same patient/slide)?
Compares feature distance between neighbours (n, n+1) with distance between random pairs.
Run from repo root:  python scripts/check_sequence.py
"""
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.data.grouping import image_features

d = pd.read_csv("data/manifests/manifest_valid.csv")
r = d[d.source_dataset == "rahman_oral_histo"].copy()
r["num"] = r.image_id.str.extract(r"_(\d+)$")[0].astype(int)
rng = np.random.default_rng(0)
rows = []
for (lab, mag), g in r.groupby(["label", "magnification"]):
    g = g.sort_values("num")
    F = np.stack([image_features(p) for p in g.path])
    nb = np.linalg.norm(F[1:] - F[:-1], axis=1).mean()
    i, j = rng.integers(0, len(g), 500), rng.integers(0, len(g), 500)
    rd = np.linalg.norm(F[i] - F[j], axis=1).mean()
    rows.append((lab, mag, len(g), round(nb, 3), round(rd, 3), round(nb / rd, 2)))
print(pd.DataFrame(rows, columns=["label", "magnification", "n", "neighbour_dist", "random_dist", "ratio"]).to_string(index=False))
