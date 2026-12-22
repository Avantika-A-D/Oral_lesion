"""Regression tests for the Phase 2 review findings (real TensorFlow required)."""
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

pytest.importorskip("tensorflow")
from src.preprocessing.pipeline import build_dataset, read_manifest_split
from src.preprocessing.transforms import preprocess_image


def _cfg(**over):
    cfg = yaml.safe_load(open("configs/preprocess.yaml"))
    cfg["classes"] = ["Normal", "OSCC"]
    cfg["augmentation"]["enabled"] = False
    cfg["batch_size"] = 8
    cfg.update(over)
    return cfg


def _make(tmp_path, n=16, size=(64, 64), split="train"):
    rows = []
    for i in range(n):
        p = tmp_path / f"i{i}.png"
        Image.fromarray(np.full((*size, 3), 10 * i, np.uint8)).save(p)
        rows.append(dict(image_id=f"i{i}", path=str(p), label="Normal" if i % 2 == 0 else "OSCC", split=split))
    m = tmp_path / "m.csv"
    pd.DataFrame(rows).to_csv(m, index=False)
    return m


def _first_pixels(ds):
    return [int(round(float(x.numpy()[0, 0, 0]) / 10)) for x, *_ in ds.unbatch()]


def test_train_order_changes_between_epochs_despite_cache(tmp_path):
    ds = build_dataset(_make(tmp_path), split="train", config=_cfg(cache=True, shuffle=True))
    e1, e2 = _first_pixels(ds), _first_pixels(ds)
    assert sorted(e1) == sorted(e2) == list(range(16))
    assert e1 != e2


def test_val_order_is_deterministic_and_never_augmented(tmp_path):
    m = _make(tmp_path, split="val")
    cfg = _cfg(); cfg["augmentation"]["enabled"] = True
    ds = build_dataset(m, split="val", config=cfg)
    assert _first_pixels(ds) == _first_pixels(ds) == list(range(16))


def test_train_augmentation_active_and_values_in_range(tmp_path):
    tmp = tmp_path; m = _make(tmp)
    rng = np.random.default_rng(0)
    for i in range(16):
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(tmp / f"i{i}.png")
    cfg = _cfg(); cfg["augmentation"]["enabled"] = True; cfg["shuffle"] = False
    ds = build_dataset(m, split="train", config=cfg)
    a = np.concatenate([x.numpy() for x, _ in ds]); b = np.concatenate([x.numpy() for x, _ in ds])
    assert a.shape == (16, 224, 224, 3) and a.min() >= 0 and a.max() <= 255
    assert not np.array_equal(a, b)                       # fresh augmentation each epoch


def test_zero_one_normalization_scales_after_cache(tmp_path):
    ds = build_dataset(_make(tmp_path, split="val"), split="val", config=_cfg(normalization="zero_one"))
    x = np.concatenate([b.numpy() for b, _ in ds])
    assert x.max() <= 1.0 and x.max() > 0.5


def test_uint8_cache_matches_direct_preprocessing(tmp_path):
    m = _make(tmp_path, split="val")
    ds = build_dataset(m, split="val", config=_cfg())
    x0 = next(iter(ds.unbatch()))[0].numpy()
    direct = preprocess_image(str(tmp_path / "i0.png"))
    assert np.abs(x0 - direct).max() <= 0.5 + 1e-6


def test_blank_tiles_do_not_crash_stain_normalization(tmp_path):
    img = np.full((64, 128, 3), 255, np.uint8); img[:, :64] = [150, 80, 130]
    p = tmp_path / "x.png"; Image.fromarray(img).save(p)
    m = tmp_path / "m.csv"
    pd.DataFrame([dict(image_id="x", path=str(p), label="Normal", split="val")]).to_csv(m, index=False)
    cfg = _cfg(); cfg["tiling"] = {"enabled": True, "patch_size": 64, "stride": 64, "min_tissue_fraction": 0.0}
    cfg["stain"]["enabled"] = True
    ds = build_dataset(m, split="val", config=cfg, return_ids=True)
    xs = list(ds.unbatch())
    assert len(xs) == 2                                   # both tiles survive, blank one falls back


def test_tissue_filter_drops_glass_but_keeps_at_least_one(tmp_path):
    img = np.full((64, 128, 3), 255, np.uint8); img[:, :64] = [150, 80, 130]
    p = tmp_path / "x.png"; Image.fromarray(img).save(p)
    m = tmp_path / "m.csv"
    pd.DataFrame([dict(image_id="x", path=str(p), label="Normal", split="val")]).to_csv(m, index=False)
    cfg = _cfg(); cfg["tiling"] = {"enabled": True, "patch_size": 64, "stride": 64, "min_tissue_fraction": 0.5}
    assert len(list(build_dataset(m, split="val", config=cfg).unbatch())) == 1
    img[:] = 255; Image.fromarray(img).save(p)            # all glass -> still one tile kept
    assert len(list(build_dataset(m, split="val", config=cfg).unbatch())) == 1


def test_return_ids_repeats_parent_id_per_tile(tmp_path):
    p = tmp_path / "x.png"; Image.fromarray(np.full((64, 128, 3), 100, np.uint8)).save(p)
    m = tmp_path / "m.csv"
    pd.DataFrame([dict(image_id="parent-1", path=str(p), label="OSCC", split="val")]).to_csv(m, index=False)
    cfg = _cfg(); cfg["tiling"] = {"enabled": True, "patch_size": 64, "stride": 64, "min_tissue_fraction": 0.0}
    out = list(build_dataset(m, split="val", config=cfg, return_ids=True).unbatch())
    assert [o[2].numpy().decode() for o in out] == ["parent-1", "parent-1"]
    assert all(int(o[1]) == 1 for o in out)


def test_backslash_paths_from_windows_manifest(tmp_path):
    m = _make(tmp_path, split="val")
    df = pd.read_csv(m); df["path"] = df["path"].str.replace("/", "\\", regex=False); df.to_csv(m, index=False)
    assert len(read_manifest_split(m, split="val", classes=["Normal", "OSCC"])) == 16
