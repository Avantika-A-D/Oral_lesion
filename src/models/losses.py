import keras


@keras.saving.register_keras_serializable(package="oral")
class SparseFocalLoss(keras.losses.Loss):
    """Focal loss on softmax probabilities with integer labels. gamma=0 equals cross-entropy."""

    def __init__(self, gamma: float = 2.0, name: str = "sparse_focal_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)

    def call(self, y_true, y_pred):
        y_true = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
        p = keras.ops.take_along_axis(y_pred, y_true[:, None], axis=1)[:, 0]
        p = keras.ops.clip(p, 1e-7, 1.0)
        return -((1.0 - p) ** self.gamma) * keras.ops.log(p)

    def get_config(self):
        cfg = super().get_config(); cfg["gamma"] = self.gamma
        return cfg


def make_loss(cfg: dict):
    name = cfg.get("name", "cross_entropy")
    if name == "cross_entropy":
        return keras.losses.SparseCategoricalCrossentropy()
    if name == "focal":
        return SparseFocalLoss(gamma=float(cfg.get("focal_gamma", 2.0)))
    raise ValueError(f"unsupported loss: {name!r}")
