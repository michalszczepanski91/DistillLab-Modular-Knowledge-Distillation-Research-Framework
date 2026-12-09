"""Dataset registry and construction."""
from distilllab.datasets.registry import DATASETS, DatasetBundle, build_dataset, register_dataset
from distilllab.datasets import synthetic, imagefolder  # noqa: F401  (registration)

__all__ = ["DATASETS", "DatasetBundle", "build_dataset", "register_dataset"]
