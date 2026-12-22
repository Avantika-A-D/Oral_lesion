"""Mean +/- std of headline metrics over several seeds.
    python scripts/aggregate_runs.py reports/results/run_s1/test reports/results/run_s2/test reports/results/run_s3/test
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

dirs = [Path(d) for d in sys.argv[1:]]
runs = [json.loads((d / "metrics.json").read_text()) for d in dirs]
keys = list(runs[0]["overall"])
rows = [{"metric": k, "mean": np.mean([r["overall"][k] for r in runs]), "std": np.std([r["overall"][k] for r in runs], ddof=1) if len(runs) > 1 else float("nan")} for k in keys]
for c in runs[0]["classes"]:
    for key in ("recall", "f1", "auc"):
        v = [r["per_class"][c][key] for r in runs]
        rows.append({"metric": f"{c}/{key}", "mean": np.mean(v), "std": np.std(v, ddof=1) if len(v) > 1 else float("nan")})
df = pd.DataFrame(rows).round(4); print(df.to_string(index=False)); df.to_csv("reports/results/seed_summary.csv", index=False)
print(f"\n{len(runs)} runs. NOTE: seeds vary initialisation/shuffle/augmentation only; the data split is fixed.")
