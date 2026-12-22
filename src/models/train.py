"""Two-stage training: (A) frozen backbone + new head, (B) fine-tune top of backbone."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import keras

from .build import build_model, logit_model, set_backbone_trainable, count_params
from .losses import make_loss
from .confidence import (fit_temperature, softmax, expected_calibration_error, nll, save_temperature)


def compute_class_weights(counts, mode: str = "balanced") -> dict[int, float] | None:
    """counts: per-class sample counts from the TRAIN split. Missing classes get weight 1."""
    if mode in (None, "none"):
        return None
    counts = np.asarray(counts, dtype=np.float64)
    k, n = len(counts), counts.sum()
    w = np.where(counts > 0, n / (k * np.maximum(counts, 1)), 1.0)
    if mode == "sqrt_balanced":
        w = np.sqrt(w)
    elif mode != "balanced":
        raise ValueError(f"unsupported class_weight mode: {mode!r}")
    return {i: float(v) for i, v in enumerate(w)}


def predict_logits(model, dataset):
    """Run the logit model over a dataset of (x, y) or (x, y, id). Returns logits, labels, ids|None."""
    lm = logit_model(model)
    L, Y, I = [], [], []
    for batch in dataset:
        x, y = batch[0], batch[1]
        L.append(lm(x, training=False).numpy()); Y.append(y.numpy())
        if len(batch) > 2:
            I.extend(b.decode() for b in batch[2].numpy())
    return np.concatenate(L), np.concatenate(Y), (I if I else None)


def _callbacks(cfg, ckpt_path, best_so_far):
    c = cfg["callbacks"]
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(c["early_stopping_patience"]),
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=float(c["reduce_lr_factor"]),
                                          patience=int(c["reduce_lr_patience"]), min_lr=float(c["min_lr"])),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True,
                                        initial_value_threshold=best_so_far),
    ]


def _plot_curves(history: pd.DataFrame, path: Path) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for col, a, title in (("loss", ax[0], "Loss"), ("accuracy", ax[1], "Accuracy")):
        a.plot(history[col].values, label="train"); a.plot(history["val_" + col].values, label="val")
        for e in history.index[history["stage"].ne(history["stage"].shift())][1:]:
            a.axvline(e, color="grey", ls="--", lw=0.8)
        a.set_title(title); a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def run_training(train_cfg: dict, pre_cfg: dict, *, manifest=None, out_dir=None,
                 train_ds=None, val_ds=None, val_eval_ds=None, class_counts=None) -> dict:
    """Datasets can be injected (used by tests); otherwise they are built from the manifest."""
    seed = int(train_cfg["seed"]); keras.utils.set_random_seed(seed)
    classes = list(train_cfg["classes"])
    if list(pre_cfg["classes"]) != classes:
        raise ValueError("classes differ between train.yaml and preprocess.yaml")
    out = Path(out_dir or train_cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)

    if train_ds is None:
        from src.preprocessing.pipeline import build_dataset, read_manifest_split
        manifest = manifest or pre_cfg.get("manifest")
        train_ds = build_dataset(manifest, split="train", config=pre_cfg)
        val_ds = build_dataset(manifest, split="val", config=pre_cfg)
        val_eval_ds = build_dataset(manifest, split="val", config=pre_cfg, return_ids=True)
        tr = read_manifest_split(manifest, split="train", classes=classes)
        class_counts = tr["label"].value_counts().reindex(classes).fillna(0).to_numpy()
    class_weight = compute_class_weights(class_counts, train_cfg.get("class_weight", "balanced")) \
        if class_counts is not None else None

    model = build_model(train_cfg["model"], image_size=pre_cfg["image_size"], num_classes=len(classes),
                        normalization=pre_cfg["normalization"])
    loss = make_loss(train_cfg["loss"])
    ckpt = out / "best.keras"
    histories, best = [], float("inf")

    for stage, key, unfreeze in (("A_head", "stage_a", 0), ("B_finetune", "stage_b", None)):
        sc = train_cfg[key]
        if int(sc["epochs"]) <= 0:
            continue
        set_backbone_trainable(model, int(sc.get("unfreeze_layers", 0)) if unfreeze is None else unfreeze)
        model.compile(optimizer=keras.optimizers.Adam(float(sc["learning_rate"])), loss=loss,
                      metrics=["accuracy"])
        print(f"[{stage}] trainable params: {count_params(model)}")
        h = model.fit(train_ds, validation_data=val_ds, epochs=int(sc["epochs"]), class_weight=class_weight,
                      callbacks=_callbacks(train_cfg, ckpt, best if np.isfinite(best) else None), verbose=2)
        df = pd.DataFrame(h.history); df["stage"] = stage; histories.append(df)
        best = min(best, float(df["val_loss"].min()))

    if ckpt.exists():
        model = keras.models.load_model(ckpt, compile=False)     # best weights across both stages
    else:
        model.save(ckpt)
    history = pd.concat(histories, ignore_index=True)
    history.to_csv(out / "history.csv", index=False)
    _plot_curves(history, out / "curves.png")

    # --- calibration on VALIDATION logits only ---
    logits, labels, ids = predict_logits(model, val_eval_ds if val_eval_ds is not None else val_ds)
    T = fit_temperature(logits, labels)
    nb = int(train_cfg["calibration"]["n_bins"])
    p0, p1 = softmax(logits), softmax(logits, T)
    from sklearn.metrics import f1_score
    summary = {
        "classes": classes, "temperature": T, "n_val_samples": int(len(labels)),
        "val_accuracy": float((p0.argmax(1) == labels).mean()),
        "val_macro_f1": float(f1_score(labels, p0.argmax(1), average="macro", labels=list(range(len(classes))),
                                       zero_division=0)),
        "val_nll_before": nll(logits, labels), "val_nll_after": nll(logits, labels, T),
        "val_ece_before": expected_calibration_error(p0, labels, nb),
        "val_ece_after": expected_calibration_error(p1, labels, nb),
        "class_weight": class_weight,
    }
    save_temperature(out / "temperature.json", T, fitted_on="validation")
    np.savez(out / "val_logits.npz", logits=logits, labels=labels, ids=np.array(ids if ids else [], dtype=str))
    (out / "classes.json").write_text(json.dumps(classes))
    (out / "config_snapshot.json").write_text(json.dumps({"train": train_cfg, "preprocess": pre_cfg}, indent=2, default=str))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary
