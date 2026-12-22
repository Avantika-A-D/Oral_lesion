"""EfficientNetB0 transfer-learning classifier.

Graph:  image -> [Rescaling(255) if inputs are [0,1]] -> backbone (EfficientNetB0, ImageNet)
        -> head (GAP -> Dropout -> Dense -> Dropout -> Dense(K) = logits) -> Softmax("probs")

Backbone and head are separate nested models so that (a) logits are reachable for temperature
scaling and (b) Grad-CAM can differentiate head(logits) w.r.t. the backbone's final feature maps.
EfficientNet's Keras application rescales/normalizes internally, so it expects pixels in [0, 255].
"""
from __future__ import annotations

import inspect

import keras
from keras import layers

BACKBONE = "backbone"
HEAD = "head"
PROBS = "probs"
TO_255 = "to_255"


def build_model(model_cfg: dict, *, image_size, num_classes: int, normalization: str = "efficientnet") -> keras.Model:
    if normalization not in ("efficientnet", "zero_one"):
        raise ValueError(f"unsupported normalization: {normalization!r}")
    h, w = int(image_size[0]), int(image_size[1])
    weights = model_cfg.get("weights", "imagenet")
    if weights in (None, "none", "None"):
        weights = None

    inputs = keras.Input((h, w, 3), name="image")
    x = layers.Rescaling(255.0, name=TO_255)(inputs) if normalization == "zero_one" else inputs

    # NOTE: keep the application's DEFAULT name while it builds. Keras derives the ImageNet weights
    # file name from it ("efficientnetb0_notop.h5"); a custom name makes the download URL 404/403.
    kwargs = dict(include_top=False, weights=weights, input_shape=(h, w, 3))
    if "include_preprocessing" in inspect.signature(keras.applications.EfficientNetB0).parameters:
        kwargs["include_preprocessing"] = True     # older Keras versions; newer ones always include it
    base = keras.applications.EfficientNetB0(**kwargs)
    backbone = keras.Model(base.input, base.output, name=BACKBONE)   # same layers/weights, our name
    feats = backbone(x)

    feat_in = keras.Input(backbone.output_shape[1:], name="features")
    z = layers.GlobalAveragePooling2D(name="gap")(feat_in)
    z = layers.Dropout(float(model_cfg.get("dropout", 0.3)), name="drop1")(z)
    units = int(model_cfg.get("head_units", 256))
    if units > 0:
        z = layers.Dense(units, activation="relu", name="fc")(z)
        z = layers.Dropout(float(model_cfg.get("dropout", 0.3)), name="drop2")(z)
    logits_out = layers.Dense(int(num_classes), name="logits")(z)
    head = keras.Model(feat_in, logits_out, name=HEAD)

    logits = head(feats)
    probs = layers.Softmax(name=PROBS)(logits)
    return keras.Model(inputs, probs, name="oral_lesion_classifier")


def logit_model(model: keras.Model) -> keras.Model:
    """Same network, but returns pre-softmax logits (needed for temperature scaling)."""
    return keras.Model(model.input, model.get_layer(PROBS).input)


def set_backbone_trainable(model: keras.Model, unfreeze_layers: int) -> None:
    """0 = backbone fully frozen. N>0 = top N backbone layers trainable, BatchNorm always frozen.

    Call model.compile(...) again afterwards for the change to take effect."""
    backbone = model.get_layer(BACKBONE)
    if unfreeze_layers <= 0:
        backbone.trainable = False
        return
    backbone.trainable = True
    cut = max(0, len(backbone.layers) - int(unfreeze_layers))
    for i, layer in enumerate(backbone.layers):
        if i < cut or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def count_params(model: keras.Model) -> dict:
    train = sum(int(keras.ops.size(w)) for w in model.trainable_weights)
    total = model.count_params()
    return {"trainable": train, "total": total}
