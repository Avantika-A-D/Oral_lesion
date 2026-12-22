"""Phase 3 CPU tests: tiny images (64px), random weights -> fast and offline."""
import json
import numpy as np
import pytest
import yaml

pytest.importorskip("tensorflow")
import keras
import tensorflow as tf

from src.models.build import build_model, logit_model, set_backbone_trainable, BACKBONE
from src.models.losses import SparseFocalLoss, make_loss
from src.models.confidence import (softmax, confidence, normalized_entropy, review_flag, fit_temperature,
                                   expected_calibration_error, nll, coverage_accuracy, save_temperature, load_temperature)
from src.models.train import compute_class_weights, run_training
from src.explain.gradcam import compute_gradcam, overlay_heatmap, to_uint8, randomization_check

SIZE = (64, 64)
MCFG = {"weights": None, "dropout": 0.2, "head_units": 16}


@pytest.fixture(scope="module")
def model():
    keras.utils.set_random_seed(0)
    return build_model(MCFG, image_size=SIZE, num_classes=4)


# ---------------- model ----------------
def test_output_shape_and_probabilities_sum_to_one(model):
    x = np.random.default_rng(0).uniform(0, 255, (5, 64, 64, 3)).astype("float32")
    p = model.predict(x, verbose=0)
    assert p.shape == (5, 4) and np.allclose(p.sum(1), 1.0, atol=1e-5) and (p >= 0).all()


def test_logit_model_matches_softmax(model):
    x = np.random.default_rng(1).uniform(0, 255, (3, 64, 64, 3)).astype("float32")
    lg = logit_model(model).predict(x, verbose=0)
    assert np.allclose(softmax(lg), model.predict(x, verbose=0), atol=1e-5)


def test_zero_one_model_equals_efficientnet_model_on_rescaled_input(model):
    zo = build_model(MCFG, image_size=SIZE, num_classes=4, normalization="zero_one")
    zo.set_weights(model.get_weights())
    x = np.random.default_rng(2).uniform(0, 255, (3, 64, 64, 3)).astype("float32")
    assert np.allclose(model.predict(x, verbose=0), zo.predict(x / 255.0, verbose=0), atol=1e-4)


def test_freezing_logic():
    m = build_model(MCFG, image_size=SIZE, num_classes=4)
    set_backbone_trainable(m, 0)
    bb = m.get_layer(BACKBONE)
    assert len(bb.trainable_weights) == 0 and len(m.trainable_weights) > 0
    set_backbone_trainable(m, 20)
    assert len(bb.trainable_weights) > 0
    bns = [l for l in bb.layers if isinstance(l, keras.layers.BatchNormalization)]
    assert bns and all(not l.trainable for l in bns)                     # BatchNorm stays frozen
    assert all(not l.trainable for l in bb.layers[:-20])                 # lower layers stay frozen


def test_save_load_roundtrip(tmp_path, model):
    f = tmp_path / "m.keras"; model.save(f)
    m2 = keras.models.load_model(f, compile=False)
    x = np.random.default_rng(3).uniform(0, 255, (2, 64, 64, 3)).astype("float32")
    assert np.allclose(model.predict(x, verbose=0), m2.predict(x, verbose=0), atol=1e-5)
    assert logit_model(m2).output_shape[-1] == 4


# ---------------- loss / weights ----------------
def test_focal_gamma_zero_equals_cross_entropy_and_downweights_easy():
    y = tf.constant([0, 1, 2]); p = tf.constant([[.7, .2, .1], [.1, .8, .1], [.3, .3, .4]])
    ce = keras.losses.SparseCategoricalCrossentropy()(y, p).numpy()
    assert np.isclose(SparseFocalLoss(gamma=0.0)(y, p).numpy(), ce, atol=1e-5)
    assert SparseFocalLoss(gamma=2.0)(y, p).numpy() < ce
    assert isinstance(make_loss({"name": "focal"}), SparseFocalLoss)


def test_class_weights():
    w = compute_class_weights([275, 57, 89, 1010], "balanced")
    assert w[1] > w[2] > w[0] > w[3]
    assert np.isclose(sum(w[i] * c for i, c in enumerate([275, 57, 89, 1010])), 1431, rtol=1e-6)
    assert compute_class_weights([5, 0, 5, 5], "balanced")[1] == 1.0
    assert compute_class_weights([1, 2], "none") is None
    assert np.isclose(compute_class_weights([10, 40], "sqrt_balanced")[0], np.sqrt(compute_class_weights([10, 40])[0]))


# ---------------- confidence ----------------
def test_confidence_entropy_and_review_flag():
    p = np.array([[0.9, 0.05, 0.03, 0.02], [0.25, 0.25, 0.25, 0.25], [0.5, 0.3, 0.1, 0.1]])
    assert np.allclose(confidence(p), [0.9, 0.25, 0.5])
    e = normalized_entropy(p); assert e[1] == pytest.approx(1.0, abs=1e-5) and e[0] < e[2] < e[1]
    assert review_flag(p, 0.7).tolist() == [False, True, True]


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(0); n, k, T_true = 4000, 4, 2.5
    z = rng.normal(0, 3, (n, k))                              # model logits (overconfident by T_true)
    probs_true = softmax(z, T_true)
    labels = np.array([rng.choice(k, p=pi / pi.sum()) for pi in probs_true.astype(np.float64)])
    T = fit_temperature(z, labels)
    assert 2.0 < T < 3.1
    assert nll(z, labels, T) < nll(z, labels, 1.0)
    assert expected_calibration_error(softmax(z, T), labels) < expected_calibration_error(softmax(z), labels)


def test_temperature_roundtrip_and_coverage_table(tmp_path):
    save_temperature(tmp_path / "t.json", 1.7, fitted_on="validation")
    assert load_temperature(tmp_path / "t.json") == pytest.approx(1.7)
    rows = coverage_accuracy(np.array([[.9, .1], [.6, .4], [.55, .45]]), np.array([0, 1, 0]), [0.5, 0.8])
    assert rows[0]["coverage"] == 1.0 and rows[1]["coverage"] == pytest.approx(1 / 3)


# ---------------- Grad-CAM ----------------
def test_gradcam_shape_range_determinism_and_class_choice(model):
    img = np.random.default_rng(4).uniform(0, 255, (64, 64, 3)).astype("float32")
    cam, cls, probs = compute_gradcam(model, img)
    cam2, cls2, _ = compute_gradcam(model, img)
    assert cam.shape == (64, 64) and cam.dtype == np.float32 and 0 <= cam.min() <= cam.max() <= 1
    assert np.array_equal(cam, cam2) and cls == cls2 == int(np.argmax(probs))
    other, c, _ = compute_gradcam(model, img, class_index=(cls + 1) % 4)
    assert c == (cls + 1) % 4 and other.shape == cam.shape


def test_gradcam_works_for_zero_one_models_and_overlay():
    zo = build_model(MCFG, image_size=SIZE, num_classes=4, normalization="zero_one")
    img = np.random.default_rng(5).uniform(0, 1, (64, 64, 3)).astype("float32")
    cam, _, _ = compute_gradcam(zo, img)
    ov = overlay_heatmap(to_uint8(img, "zero_one"), cam)
    assert ov.shape == (64, 64, 3) and ov.dtype == np.uint8


def test_gradcam_changes_when_weights_are_randomized(model):
    rng = np.random.default_rng(6)
    img = rng.uniform(0, 255, (64, 64, 3)).astype("float32")
    assert randomization_check(model, img) < 0.9


# ---------------- end-to-end tiny training ----------------
def _tiny_dataset(n_per_class=6, seed=0):
    rng = np.random.default_rng(seed)
    colors = np.array([[220, 40, 40], [40, 220, 40], [40, 40, 220], [220, 220, 40]], dtype=np.float32)
    X, y = [], []
    for c in range(4):
        for _ in range(n_per_class):
            X.append(np.clip(colors[c] + rng.normal(0, 10, (64, 64, 3)), 0, 255))
            y.append(c)
    X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)
    ids = np.array([f"img{i}" for i in range(len(y))])
    return X, y, ids


def _fake_backbone(monkeypatch):
    """Small conv+BN stand-in for EfficientNetB0 so the training FLOW is tested quickly.
    (Random-weight EfficientNet emits ~1e-6 features, so it cannot train a frozen head; with ImageNet
    weights it can. ImageNet weights cannot be downloaded in CI, hence the stand-in.)"""
    from keras import layers
    def fake(**kw):
        i = keras.Input(kw["input_shape"])
        x = layers.Rescaling(1 / 255.0)(i)
        x = layers.Conv2D(8, 3, strides=4, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu")(x)
        return keras.Model(i, x, name=kw.get("name", "fake_backbone"))
    monkeypatch.setattr(keras.applications, "EfficientNetB0", fake)


def test_overfits_tiny_subset_and_writes_artifacts(tmp_path, monkeypatch):
    _fake_backbone(monkeypatch)
    X, y, ids = _tiny_dataset()
    mk = lambda *a: tf.data.Dataset.from_tensor_slices(a).batch(8)
    cfg = yaml.safe_load(open("configs/train.yaml"))
    cfg["model"].update(weights=None, head_units=16, dropout=0.0)
    cfg["stage_a"].update(epochs=80, learning_rate=3e-2); cfg["stage_b"].update(epochs=2, learning_rate=1e-4, unfreeze_layers=3)
    cfg["callbacks"]["early_stopping_patience"] = 80
    pre = {"classes": cfg["classes"], "image_size": [64, 64], "normalization": "efficientnet"}
    out = tmp_path / "run"
    s = run_training(cfg, pre, out_dir=out, train_ds=mk(X, y), val_ds=mk(X, y), val_eval_ds=mk(X, y, ids),
                     class_counts=[6, 6, 6, 6])
    assert s["val_accuracy"] >= 0.95 and s["val_macro_f1"] >= 0.9           # it can fit 24 images
    for f in ["best.keras", "history.csv", "curves.png", "temperature.json", "val_logits.npz",
              "classes.json", "config_snapshot.json", "summary.json"]:
        assert (out / f).exists(), f
    z = np.load(out / "val_logits.npz"); assert z["logits"].shape == (24, 4) and len(z["ids"]) == 24
    assert json.loads((out / "classes.json").read_text()) == cfg["classes"]
    assert s["val_nll_after"] <= s["val_nll_before"] + 1e-6                 # calibration never hurts on val


def test_class_mismatch_is_rejected(tmp_path):
    cfg = yaml.safe_load(open("configs/train.yaml"))
    with pytest.raises(ValueError, match="classes differ"):
        run_training(cfg, {"classes": ["a", "b"], "image_size": [64, 64], "normalization": "efficientnet"},
                     out_dir=tmp_path)


def test_colab_notebook_is_valid_json_and_uses_smoke_then_real_run():
    nb = json.load(open("notebooks/train_colab.ipynb"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert nb["nbformat"] == 4 and "scripts/train.py --smoke" in src and "split_manifest.csv" in src
    assert "grep -vi tensorflow" in src and "assert gpus" in src and "missing files" in src


def test_imagenet_weights_file_name_is_the_official_one(monkeypatch):
    """Regression: naming the backbone 'backbone' made Keras request backbone_notop.h5 (HTTP 403)."""
    fu = pytest.importorskip("keras.src.utils.file_utils")
    seen = []

    def fake_get_file(fname=None, origin=None, *a, **k):
        seen.append(fname or str(origin)); raise RuntimeError("stop-after-capture")

    monkeypatch.setattr(fu, "get_file", fake_get_file)
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        build_model({"weights": "imagenet"}, image_size=(224, 224), num_classes=4)
    assert seen and seen[0].startswith("efficientnetb0") and "notop" in seen[0]


def test_backbone_layer_is_named_backbone_after_wrapping(model):
    assert model.get_layer(BACKBONE).name == "backbone" and model.get_layer("head").name == "head"
