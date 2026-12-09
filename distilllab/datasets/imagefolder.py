"""ImageFolder-style datasets: generic ``imagefolder``, ``imagenette`` and ``imagenet1k``.

Expected layout:  <root>/train/<wnid or class>/*.JPEG  and  <root>/val/<wnid or class>/*.JPEG
(ImageNet validation images must be sorted into class folders.)
Evaluation only: without <root>/train the bundle has test (= official val) only; training refuses it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image
from timm.data import ImageNetInfo, create_transform
from timm.data import auto_augment as _timm_aa
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from distilllab.config import ConfigError, DatasetConfig
from distilllab.datasets.registry import DatasetBundle, limit, register_dataset, stratified_holdout


_timm_posterize = _timm_aa.posterize


def _posterize_zero_bits(img, bits_to_keep, **kw):
    """timm's RandAugment 'PosterizeIncreasing' may ask to keep 0 bits (intended: a black image, which is what
    Pillow < 12 returned). Pillow >= 12 raises ValueError instead, which kills ImageNet training. Same result."""
    if bits_to_keep <= 0:
        return Image.new(img.mode, img.size)
    return _timm_posterize(img, bits_to_keep, **kw)


for _op in ("Posterize", "PosterizeIncreasing", "PosterizeOriginal"):
    if _timm_aa.NAME_TO_OP.get(_op) is _timm_posterize:
        _timm_aa.NAME_TO_OP[_op] = _posterize_zero_bits


def build_transforms(cfg: DatasetConfig, image_size: int):
    pp, aug = cfg.preprocessing, cfg.augmentation
    common = dict(input_size=(3, image_size, image_size), interpolation=pp.interpolation,
                  mean=tuple(pp.mean), std=tuple(pp.std))
    train_tf = create_transform(is_training=True, scale=tuple(aug.scale), ratio=tuple(aug.ratio),
                                hflip=aug.hflip, vflip=0.0, color_jitter=aug.color_jitter,
                                auto_augment=aug.auto_augment, re_prob=aug.re_prob, **common)
    eval_tf = create_transform(is_training=False, crop_pct=pp.crop_pct, **common)
    return train_tf, eval_tf


def _root(cfg: DatasetConfig, default_subdir: Optional[str] = None) -> Path:
    if not cfg.root:
        raise ConfigError(f"dataset.root must be set for dataset {cfg.name!r}")
    root = Path(cfg.root)
    if default_subdir and not (root / "train").is_dir() and (root / default_subdir / "train").is_dir():
        root = root / default_subdir
    if not (root / "val").is_dir():
        raise ConfigError(
            f"dataset {cfg.name!r}: expected directory {root / 'val'} (layout <root>/train/<class>/..., "
            f"<root>/val/<class>/...; train may be absent for evaluation only). "
            f"The dataset is not downloaded automatically; see README.md."
        )
    return root


def _build(cfg: DatasetConfig, image_size: int, root: Path, wnid_classes: bool) -> DatasetBundle:
    train_tf, eval_tf = build_transforms(cfg, image_size)
    test = ImageFolder(str(root / "val"), transform=eval_tf)
    classes = list(test.classes)
    train = val = None
    train_size = 0
    if (root / "train").is_dir():
        train_full = ImageFolder(str(root / "train"), transform=train_tf)
        train_eval_view = ImageFolder(str(root / "train"), transform=eval_tf)  # same files, eval transform
        if train_full.classes != classes:
            raise ConfigError(f"train/val class folders differ under {root}")
        train_size = len(train_full)
        if cfg.holdout_fraction > 0:
            keep, hold = stratified_holdout(train_full.targets, cfg.holdout_fraction, cfg.split_seed)
            train, val = Subset(train_full, keep), Subset(train_eval_view, hold)
        else:
            train, val = train_full, None

    teacher_idx = None
    if wnid_classes:
        info = ImageNetInfo()
        names = info.label_names()
        missing = [c for c in classes if c not in names]
        if missing:
            raise ConfigError(f"class folders {missing[:5]} are not ImageNet-1k wnids")
        teacher_idx = [names.index(c) for c in classes]
        class_names = [info.index_to_description(i) for i in teacher_idx]
    else:
        class_names = classes

    bundle = DatasetBundle(
        train=limit(train, cfg.limit_train, cfg.split_seed),
        val=limit(val, cfg.limit_val, cfg.split_seed),
        test=limit(test, cfg.limit_test, cfg.split_seed),
        num_classes=len(classes),
        class_names=class_names,
        teacher_class_indices=teacher_idx,
        info={
            "root": str(root.resolve()),
            "class_folders": classes,
            "teacher_class_indices": teacher_idx,
            "official_train_size": train_size,
            "official_val_size": len(test),
            "split_protocol": ("train/val = stratified hold-out of official train "
                               f"(fraction={cfg.holdout_fraction}, split_seed={cfg.split_seed}); "
                               "test = official val") if train_size else
                              "evaluation only: no train split present; test = official val",
            "train_transform": repr(train_tf),
            "eval_transform": repr(eval_tf),
        },
    )
    return bundle


@register_dataset("imagefolder")
def build_imagefolder(cfg: DatasetConfig, image_size: int) -> DatasetBundle:
    return _build(cfg, image_size, _root(cfg), wnid_classes=False)


@register_dataset("imagenette")
def build_imagenette(cfg: DatasetConfig, image_size: int) -> DatasetBundle:
    """Imagenette (fast.ai): 10 easily classified ImageNet classes; folder names are wnids, so the
    ImageNet-1k teacher's logits can be restricted to these 10 classes (teacher.class_subset)."""
    root = _root(cfg, default_subdir="imagenette2-320")
    b = _build(cfg, image_size, root, wnid_classes=True)
    if b.num_classes != 10:
        raise ConfigError(f"imagenette: expected 10 classes, found {b.num_classes} under {root}")
    return b


@register_dataset("imagenet1k")
def build_imagenet1k(cfg: DatasetConfig, image_size: int) -> DatasetBundle:
    root = _root(cfg)
    b = _build(cfg, image_size, root, wnid_classes=True)
    if b.num_classes != 1000 or b.teacher_class_indices != list(range(1000)):
        raise ConfigError("imagenet1k: expected the 1000 standard wnid folders in canonical order")
    return b
