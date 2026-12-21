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
