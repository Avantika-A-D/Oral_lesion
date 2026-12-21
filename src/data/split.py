"""Patient-level 80/10/10 split with class stratification (StratifiedGroupKFold)."""
from __future__ import annotations
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


class LeakageError(RuntimeError):
    pass


def make_split(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["split"]
    seed = cfg["project"]["seed"]
    sgkf = StratifiedGroupKFold(n_splits=s["n_folds"], shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=df.index)
    for k, (_, test_idx) in enumerate(sgkf.split(df, df["label"], groups=df["patient_id"])):
        fold.iloc[test_idx] = k
    out = df.copy()
    out["split"] = "train"
    out.loc[fold == s["val_fold"], "split"] = "val"
    out.loc[fold == s["test_fold"], "split"] = "test"
    check_no_leakage(out)
    return out


def check_no_leakage(df: pd.DataFrame) -> None:
    """Raise if any patient or any identical file appears in more than one split."""
    n = df.groupby("patient_id")["split"].nunique()
    leaked = n[n > 1]
    if len(leaked):
        raise LeakageError(f"{len(leaked)} patients span multiple splits, e.g. {list(leaked.index[:5])}")
    if "sha256" in df.columns:
        h = df.groupby("sha256")["split"].nunique()
        if (h > 1).any():
            raise LeakageError("identical image bytes appear in multiple splits")


def missing_classes(df: pd.DataFrame, classes: list[str]) -> dict[str, list[str]]:
    """Which classes are absent from each split (should be empty)."""
    res = {}
    for sp in ("train", "val", "test"):
        present = set(df.loc[df["split"] == sp, "label"])
        miss = [c for c in classes if c not in present]
        if miss:
            res[sp] = miss
    return res
