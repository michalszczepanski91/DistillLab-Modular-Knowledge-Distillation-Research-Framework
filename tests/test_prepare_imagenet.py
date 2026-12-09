"""ImageNet-1k preparation from Hub parquet shards, and evaluation-only datasets (no train split)."""
import io

import pytest
from PIL import Image

from distilllab.cli.prepare_imagenet import convert_shards, hub_wnids
from distilllab.config import ConfigError, DatasetConfig
from distilllab.datasets.registry import build_dataset

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

WNIDS = [f"n{i:08d}" for i in range(1000)]


def test_hub_wnids_reads_both_literal_forms():
    body = ", ".join(f'"{w}": "class {i}"' for i, w in enumerate(WNIDS))
    assert hub_wnids(f"from collections import OrderedDict\nIMAGENET2012_CLASSES = OrderedDict({{{body}}})\n") == WNIDS
    pairs = ", ".join(f'("{w}", "class {i}")' for i, w in enumerate(WNIDS))
    assert hub_wnids(f"X = OrderedDict([{pairs}])\n") == WNIDS
    with pytest.raises(ValueError):
        hub_wnids("X = {'n1': 'a'}\n")


def _jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_convert_shards_writes_class_folders_unchanged(tmp_path):
    rows = [({"bytes": _jpeg((i, 0, 0)), "path": f"ILSVRC2012_val_{i:08d}.JPEG"}, i % 3) for i in range(6)]
    shard = tmp_path / "validation-00000-of-00001.parquet"
    pq.write_table(pa.table({"image": [r[0] for r in rows], "label": [r[1] for r in rows]}), shard)
    out = tmp_path / "val"
    counts = convert_shards([shard], WNIDS, out, "validation")
    assert dict(counts) == {WNIDS[0]: 2, WNIDS[1]: 2, WNIDS[2]: 2}
    assert (out / WNIDS[1] / "ILSVRC2012_val_00000004.JPEG").read_bytes() == rows[4][0]["bytes"]
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"image": [rows[0][0]], "label": [-1]}), bad)  # the unlabeled test split
    with pytest.raises(ValueError):
        convert_shards([bad], WNIDS, tmp_path / "val2", "test")


def test_imagefolder_without_train_is_evaluation_only(tmp_path):
    for c in ("a", "b"):
        (tmp_path / "val" / c).mkdir(parents=True)
        Image.new("RGB", (40, 40)).save(tmp_path / "val" / c / "x.png")
    b = build_dataset(DatasetConfig(name="imagefolder", root=str(tmp_path)), 32)
    assert b.train is None and b.val is None and len(b.test) == 2 and b.num_classes == 2
    assert b.info["sizes"]["train"] == 0 and "evaluation only" in b.info["split_protocol"]
    with pytest.raises(ConfigError):
        build_dataset(DatasetConfig(name="imagefolder", root=str(tmp_path / "missing")), 32)


def test_loader_never_uses_more_workers_than_usable_cores(caplog):
    import torch

    from distilllab.runner import make_loader, usable_cpus

    ds = torch.utils.data.TensorDataset(torch.zeros(4, 1))
    ld = make_loader(ds, 2, usable_cpus() + 5, torch.device("cpu"), train=False)
    assert ld.num_workers == usable_cpus()
    assert "CPU cores are usable" in caplog.text


def test_randaugment_posterize_zero_bits_gives_black_image():
    """Pillow >= 12 rejects posterize(bits=0); timm's RandAugment can request it (DeiT recipe of imagenet1k.yaml)."""
    import numpy as np
    from timm.data import auto_augment as aa

    import distilllab.datasets.imagefolder  # noqa: F401  (installs the compatibility op)

    img = Image.new("RGB", (16, 16), (200, 120, 40))
    out = aa.NAME_TO_OP["PosterizeIncreasing"](img, 0)
    assert np.asarray(out).max() == 0 and out.size == img.size and out.mode == "RGB"
    assert np.asarray(aa.NAME_TO_OP["Posterize"](img, 2)).max() == 192  # 200 -> keep 2 MSB


def test_deit_train_transform_runs_on_many_images():
    from distilllab.datasets.imagefolder import build_transforms

    cfg = DatasetConfig(name="imagenet1k", root="unused")
    cfg.augmentation.auto_augment = "rand-m9-mstd0.5-inc1"
    cfg.augmentation.re_prob = 0.25
    train_tf, _ = build_transforms(cfg, 32)
    rng = __import__("numpy").random.default_rng(0)
    for _ in range(400):  # enough draws to hit PosterizeIncreasing at maximal magnitude
        train_tf(Image.fromarray(rng.integers(0, 256, (40, 40, 3), dtype="uint8")))
