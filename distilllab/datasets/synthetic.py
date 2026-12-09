"""Small deterministic synthetic datasets (Level A functional validation).

Modes:
  * ``class_patterns``: each class has a fixed random prototype image; samples are
    prototype + Gaussian noise -> learnable, test accuracy is meaningful.
  * ``random_labels``: i.i.d. noise images with random labels -> only memorization is possible
    (used for overfitting tests).
Images are generated directly in normalized space; no augmentation.
"""
from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

from distilllab.config import ConfigError, DatasetConfig
from distilllab.datasets.registry import DatasetBundle, register_dataset

DEFAULTS = {"num_classes": 10, "train_size": 256, "val_size": 64, "test_size": 64,
            "mode": "class_patterns", "noise_std": 1.0, "channels": 3}


def _make(n, num_classes, image_size, mode, noise, protos, gen, channels):
    y = torch.randint(0, num_classes, (n,), generator=gen)
    x = torch.randn(n, channels, image_size, image_size, generator=gen) * noise
    if mode == "class_patterns":
        x = x + protos[y]
    return TensorDataset(x, y)


@register_dataset("synthetic")
def build_synthetic(cfg: DatasetConfig, image_size: int) -> DatasetBundle:
    unknown = set(cfg.synthetic) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f"dataset.synthetic: unknown keys {sorted(unknown)}; allowed {sorted(DEFAULTS)}")
    p = {**DEFAULTS, **cfg.synthetic}
    if p["mode"] not in ("class_patterns", "random_labels"):
        raise ConfigError("dataset.synthetic.mode must be class_patterns or random_labels")
    gen = torch.Generator().manual_seed(cfg.split_seed)
    k, c = int(p["num_classes"]), int(p["channels"])
    protos = torch.randn(k, c, image_size, image_size, generator=gen)
    mk = lambda n: _make(int(n), k, image_size, p["mode"], float(p["noise_std"]), protos, gen, c)  # noqa: E731
    train, val, test = mk(p["train_size"]), mk(p["val_size"]), mk(p["test_size"])
    if p["mode"] == "random_labels":  # memorization check: evaluate on the training samples
        val = test = train
    return DatasetBundle(train=train, val=val if len(val) else None, test=test if len(test) else None,
                         num_classes=k, class_names=[f"class_{i}" for i in range(k)],
                         info={"generator": "synthetic", **p, "split_seed": cfg.split_seed})
