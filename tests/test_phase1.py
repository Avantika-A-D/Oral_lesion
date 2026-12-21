import pandas as pd
import pytest
from PIL import Image

from src.data.ingest import ingest_all, map_label
from src.data.validate import validate_manifest
from src.data.split import make_split, check_no_leakage, LeakageError, missing_classes
from src.data.audit import audit
from src.data.schema import MANIFEST_COLUMNS


def test_label_rules_order(synth_cfg):
    r = synth_cfg["label_rules"]
    assert map_label("Leukoplakia without dysplasia", r) == "OPMD"
    assert map_label("Leukoplakia with dysplasia", r) == "Dysplasia"
    assert map_label("OSCC", r) == "OSCC"
    assert map_label("Normal epithelium", r) == "Normal"
    assert map_label("something else", r) is None


def test_ingest_schema_and_exclusions(synth_cfg):
    df = ingest_all(synth_cfg)
    assert list(df.columns) == MANIFEST_COLUMNS
    assert not df["path"].str.contains("patches").any()
    assert set(df["label"]) == set(synth_cfg["classes"])
    assert df["image_id"].is_unique
    nd = df[df.source_dataset == "ndb_ufes"]
    assert (nd.group_quality == "real").all()
    ra = df[df.source_dataset == "rahman_oral_histo"]
    assert (ra.group_quality == "per_image_proxy").all()
    assert set(ra.magnification) == {"100x", "400x"}


def test_validate_rejects_bad_files(synth_cfg, tmp_path):
    df = ingest_all(synth_cfg)
    bad_path = tmp_path / "corrupt.png"; bad_path.write_bytes(b"not an image")
    small = tmp_path / "small.png"; Image.new("RGB", (50, 50)).save(small)
    extra = df.iloc[:3].copy()
    extra["image_id"] = ["x1", "x2", "x3"]
    extra["path"] = [str(bad_path), str(small), str(tmp_path / "nope.png")]
    good, bad = validate_manifest(pd.concat([df, extra], ignore_index=True), synth_cfg)
    reasons = set(bad["reject_reason"])
    assert any(r.startswith("unreadable") for r in reasons)
    assert any(r.startswith("too_small") for r in reasons)
    assert "file_missing" in reasons
    assert len(good) == len(df)


def test_split_no_patient_overlap_and_ratios(synth_cfg):
    good, _ = validate_manifest(ingest_all(synth_cfg), synth_cfg)
    sp = make_split(good, synth_cfg)
    assert sp.groupby("patient_id")["split"].nunique().max() == 1
    frac = sp["split"].value_counts(normalize=True)
    assert 0.70 < frac["train"] < 0.90
    assert frac["val"] > 0.03 and frac["test"] > 0.03


def test_split_deterministic(synth_cfg):
    good, _ = validate_manifest(ingest_all(synth_cfg), synth_cfg)
    a = make_split(good, synth_cfg)["split"].tolist()
    b = make_split(good, synth_cfg)["split"].tolist()
    assert a == b


def test_leakage_detector_fires(synth_cfg):
    good, _ = validate_manifest(ingest_all(synth_cfg), synth_cfg)
    sp = make_split(good, synth_cfg)
    pid = sp.iloc[0]["patient_id"]
    sp.loc[sp.index[0], "split"] = "test" if sp.iloc[0]["split"] != "test" else "train"
    # force the same patient into two splits
    same = sp[sp.patient_id == pid]
    if same["split"].nunique() == 1 and len(same) > 1:
        sp.loc[same.index[1], "split"] = "val" if same.iloc[0]["split"] != "val" else "train"
    with pytest.raises(LeakageError):
        check_no_leakage(sp)


def test_audit_flags(synth_cfg, tmp_path):
    good, bad = validate_manifest(ingest_all(synth_cfg), synth_cfg)
    sp = make_split(good, synth_cfg)
    rep = audit(sp, bad, synth_cfg, tmp_path / "rep")
    assert any("PATIENT_ID_PROXY" in f for f in rep["flags"])
    assert any("SOURCE_SHORTCUT_RISK" in f and "Normal" in f for f in rep["flags"])
    assert (tmp_path / "rep" / "audit.json").exists()
    assert missing_classes(sp, synth_cfg["classes"]) == {}


def test_label_conflict_duplicates_rejected_entirely(synth_cfg):
    import shutil, pathlib
    root = pathlib.Path(synth_cfg["datasets"]["rahman_oral_histo"]["root"])
    src = root / "100x" / "Normal" / "Normal_100x_0.jpg"
    shutil.copy(src, root / "100x" / "OSCC" / "OSCC_copy_of_normal.jpg")      # different label, same bytes
    shutil.copy(root / "100x" / "OSCC" / "OSCC_100x_1.jpg",
                root / "100x" / "OSCC" / "OSCC_dup_same_label.jpg")           # same label, same bytes
    df = ingest_all(synth_cfg)
    good, bad = validate_manifest(df, synth_cfg)
    reasons = bad.set_index("image_id")["reject_reason"].to_dict()
    kept_ids = set(good["image_id"])
    assert not any("Normal_100x_0" in i for i in kept_ids)                    # original removed too
    assert not any("OSCC_copy_of_normal" in i for i in kept_ids)
    assert sum(r == "label_conflict_duplicate" for r in reasons.values()) == 2
    assert sum(r == "exact_duplicate" for r in reasons.values()) == 1         # same-label dup: one copy survives


# ---------------- grouping (option A) ----------------
def test_assign_groups_structure(synth_cfg):
    from src.data.grouping import assign_groups
    good, _ = validate_manifest(ingest_all(synth_cfg), synth_cfg)
    g = assign_groups(good, synth_cfg)
    ra = g[g.source_dataset == "rahman_oral_histo"]
    nd = g[g.source_dataset == "ndb_ufes"]
    assert (ra.group_quality == "approx_cluster").all()
    assert (nd.group_quality == "real").all() and (nd.patient_id == good[good.source_dataset == "ndb_ufes"].patient_id).all()
    assert ra.patient_id.nunique() < len(ra)                      # images were actually grouped
    # a cluster never mixes labels or magnifications
    assert (ra.groupby("patient_id")["label"].nunique() == 1).all()
    assert (ra.groupby("patient_id")["magnification"].nunique() == 1).all()
    # deterministic
    assert assign_groups(good, synth_cfg)["patient_id"].tolist() == g["patient_id"].tolist()


def test_split_after_grouping_has_no_cluster_leakage(synth_cfg):
    from src.data.grouping import assign_groups
    good, _ = validate_manifest(ingest_all(synth_cfg), synth_cfg)
    synth_cfg["grouping"]["images_per_group"] = 3      # tiny synthetic data: need enough groups for 10 folds
    sp = make_split(assign_groups(good, synth_cfg), synth_cfg)
    assert sp.groupby("patient_id")["split"].nunique().max() == 1
    assert missing_classes(sp, synth_cfg["classes"]) == {}


def test_grouping_recovers_synthetic_patients(synth_cfg, tmp_path):
    """Images of one 'patient' share a colour cast; clustering must beat a random baseline."""
    import numpy as np
    from src.data.grouping import evaluate_grouping
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(20):
        base = rng.integers(40, 215, 3)
        for k in range(4):
            arr = np.clip(base + rng.normal(0, 8, (96, 128, 3)), 0, 255).astype(np.uint8)
            p = tmp_path / f"s_{pid}_{k}.png"
            Image.fromarray(arr).save(p)
            rows.append({"path": str(p), "label": "OSCC", "patient_id": f"p{pid}"})
    res = evaluate_grouping(pd.DataFrame(rows), synth_cfg, ipg_values=(4,))
    r = res.iloc[0]
    assert r.visual_recall > 0.8
    assert r.visual_recall > 3 * r.random_baseline


def test_sequence_clustering_is_contiguous_and_finds_blocks(synth_cfg, tmp_path):
    import numpy as np
    from src.data.grouping import assign_groups, file_numbers
    rng = np.random.default_rng(3)
    rows = []
    for n in range(1, 61):                     # 12 'patients' of 5 consecutive images, shuffled colours
        block = (n - 1) // 5
        base = np.array([30 + 17 * (block * 7 % 12), 200 - 13 * (block * 5 % 12), 60 + 11 * (block * 3 % 12)])
        a = np.clip(base + rng.normal(0, 6, (96, 128, 3)), 0, 255).astype(np.uint8)
        p = tmp_path / f"OSCC_100x_{n}.png"; Image.fromarray(a).save(p)
        rows.append({"image_id": f"rahman_oral_histo__x/OSCC_100x_{n}", "path": str(p), "patient_id": f"rahman_oral_histo__img_{n}",
                     "group_quality": "per_image_proxy", "label": "OSCC", "modality": "histopathology",
                     "source_dataset": "rahman_oral_histo", "magnification": "100x"})
    cfg = dict(synth_cfg); cfg["grouping"] = {"enabled": True, "method": "sequence_cluster", "images_per_group": 5, "thumb_weight": 0.5}
    g = assign_groups(pd.DataFrame(rows), cfg)
    g["n"] = file_numbers(g["image_id"])
    for _, sub in g.groupby("patient_id"):             # every cluster is a run of consecutive numbers
        n = np.sort(sub["n"].to_numpy()); assert (np.diff(n) == 1).all()
    true_block = (g["n"] - 1) // 5
    assert g.groupby("patient_id")["n"].apply(lambda x: ((x - 1) // 5).nunique()).max() == 1   # no block split across clusters
