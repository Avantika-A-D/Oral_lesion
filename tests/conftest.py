import copy
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.config import load_config


def _img(path, seed, size=(256, 256)):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


@pytest.fixture
def synth_cfg(tmp_path):
    """Synthetic stand-ins for both datasets (no real data in CI)."""
    cfg = copy.deepcopy(load_config("configs/default.yaml"))
    nd, ra = tmp_path / "ndb", tmp_path / "rahman"
    rows, seed = [], 0
    labels = ["Leukoplakia with dysplasia", "Leukoplakia without dysplasia", "OSCC"]
    for pid in range(30):                      # 30 patients, 3 images each
        lab = labels[pid % 3]
        for k in range(3):
            seed += 1
            name = f"p{pid}_{k}.png"
            _img(nd / "images" / name, seed)
            rows.append({"image": name, "diagnosis": lab, "patient_id": pid})
    pd.DataFrame(rows).to_csv(nd / "ndb-ufes.csv", index=False)
    _img(nd / "patches" / "ignored.png", 9999)  # must be excluded
    for cls in ("Normal", "OSCC"):
        for mag in ("100x", "400x"):
            for i in range(40):
                seed += 1
                _img(ra / mag / cls / f"{cls}_{mag}_{i}.jpg", seed)
    cfg["datasets"]["ndb_ufes"]["root"] = str(nd)
    cfg["datasets"]["ndb_ufes"]["metadata_csv"] = str(nd / "ndb-ufes.csv")
    cfg["datasets"]["rahman_oral_histo"]["root"] = str(ra)
    cfg["paths"]["manifests"] = str(tmp_path / "manifests")
    cfg["paths"]["reports"] = str(tmp_path / "reports")
    return cfg
