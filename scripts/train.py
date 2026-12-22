"""Train the classifier.  Run from the repo root, e.g. on a Colab/Kaggle GPU:

    python scripts/train.py --manifest data/manifests/split_manifest.csv --out artifacts/run_001
    python scripts/train.py --smoke      # tiny CPU run, random weights, to verify the plumbing
"""
import argparse, sys
sys.path.insert(0, ".")
import yaml
from src.models.train import run_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--preprocess-config", default="configs/preprocess.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None, help="override seed (splits stay fixed; only init/shuffle/augmentation change)")
    ap.add_argument("--allow-cpu", action="store_true", help="train without a GPU (hours; not recommended)")
    ap.add_argument("--smoke", action="store_true", help="1+1 epochs, random weights")
    a = ap.parse_args()
    import tensorflow as tf
    if not tf.config.list_physical_devices("GPU") and not (a.smoke or a.allow_cpu):
        sys.exit("No GPU detected: a full run on CPU would take hours. Switch the runtime to a GPU (Colab: Runtime > "
                 "Change runtime type > T4) or pass --allow-cpu. If a GPU is selected, TensorFlow may have been "
                 "reinstalled by pip: restart the session and do not install tensorflow.")
    tcfg = yaml.safe_load(open(a.train_config)); pcfg = yaml.safe_load(open(a.preprocess_config))
    if a.seed is not None:
        tcfg["seed"] = a.seed; pcfg["seed"] = a.seed
    if a.smoke:
        tcfg["model"]["weights"] = None
        tcfg["stage_a"]["epochs"] = 1; tcfg["stage_b"]["epochs"] = 1
    run_training(tcfg, pcfg, manifest=a.manifest, out_dir=a.out)


if __name__ == "__main__":
    main()
