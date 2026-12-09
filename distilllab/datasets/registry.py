"""Dataset interface.

Split protocol (see docs/EXPERIMENT_PROTOCOL.md):
  * ``train`` - optimized on (augmented).
  * ``val``   - held-out part of the official *training* split, used for monitoring and
                best-checkpoint selection. Selected with ``dataset.split_seed`` (shared by all runs).
  * ``test``  - the dataset's official validation split; used only for final reporting.
Nothing in ``val``/``test`` is ever used to update parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
from torch.utils.data import Dataset, Subset

from distilllab.config import ConfigError, DatasetConfig

DATASETS: dict[str, Callable[..., "DatasetBundle"]] = {}


def register_dataset(name: str):
    def deco(fn):
        DATASETS[name] = fn
        return fn

    return deco


@dataclass
class DatasetBundle:
    train: Optional[Dataset]  # None: evaluation-only dataset (no train split on disk)
    val: Optional[Dataset]
    test: Optional[Dataset]
    num_classes: int
    class_names: list[str]
    # Index of each dataset class in the teacher's (ImageNet-1k) label space, when defined.
    teacher_class_indices: Optional[list[int]] = None
    info: dict[str, Any] = field(default_factory=dict)


def build_dataset(cfg: DatasetConfig, image_size: int) -> DatasetBundle:
    if cfg.name not in DATASETS:
        raise ConfigError(f"unknown dataset {cfg.name!r}; available: {sorted(DATASETS)}")
    bundle = DATASETS[cfg.name](cfg, image_size)
    bundle.info.setdefault("sizes", {
        "train": len(bundle.train) if bundle.train is not None else 0,
        "val": len(bundle.val) if bundle.val is not None else 0,
        "test": len(bundle.test) if bundle.test is not None else 0,
    })
    return bundle


def stratified_holdout(targets: list[int], fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Deterministic per-class split of indices into (keep, holdout)."""
    g = torch.Generator().manual_seed(seed)
    by_class: dict[int, list[int]] = {}
    for i, t in enumerate(targets):
        by_class.setdefault(int(t), []).append(i)
    keep, hold = [], []
    for c in sorted(by_class):
        idx = by_class[c]
        perm = torch.randperm(len(idx), generator=g).tolist()
        n_hold = int(round(len(idx) * fraction))
        hold += [idx[j] for j in perm[:n_hold]]
        keep += [idx[j] for j in perm[n_hold:]]
    return sorted(keep), sorted(hold)


def limit(ds: Optional[Dataset], n: Optional[int], seed: int) -> Optional[Dataset]:
    """Deterministic random subset of size n (smoke tests / budget-limited experiments)."""
    if ds is None or n is None or n >= len(ds):
        return ds
    g = torch.Generator().manual_seed(seed + 7919)
    idx = sorted(torch.randperm(len(ds), generator=g)[:n].tolist())
    return Subset(ds, idx)
