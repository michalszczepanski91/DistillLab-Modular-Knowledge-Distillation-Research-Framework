import copy
import os

import pytest
import torch

from distilllab.config import config_from_dict

TINY_TEACHER = {
    "provider": "timm", "architecture": "vit_tiny_patch16_224", "pretrained": False, "num_classes": 10,
    "model_kwargs": {"img_size": 32, "patch_size": 8, "embed_dim": 64, "depth": 4, "num_heads": 2},
}
TINY_STUDENT = {"image_size": 32, "patch_size": 8, "embed_dim": 64, "depth": 2, "num_heads": 2, "num_classes": 10}


def tiny_raw(**sections) -> dict:
    raw = {
        "experiment": {"name": "test", "seed": 0},
        "teacher": copy.deepcopy(TINY_TEACHER),
        "student": copy.deepcopy(TINY_STUDENT),
        "distillation": {"objectives": [{"type": "cross_entropy", "weight": 1.0}]},
        "dataset": {"name": "synthetic", "num_workers": 0,
                    "synthetic": {"num_classes": 10, "train_size": 64, "val_size": 32, "test_size": 32}},
        "training": {"epochs": 2, "batch_size": 16, "device": "cpu", "log_every": 2,
                     "optimizer": {"learning_rate": 1e-3}},
        "evaluation": {"complexity": False},
        "output": {"tensorboard": False},
    }
    for k, v in sections.items():
        if isinstance(v, dict) and isinstance(raw.get(k), dict):
            raw[k].update(v)
        else:
            raw[k] = v
    return raw


@pytest.fixture
def tiny_cfg_factory(tmp_path):
    def make(**sections):
        raw = tiny_raw(**sections)
        raw.setdefault("output", {})["root"] = str(tmp_path / "experiments")
        return config_from_dict(raw)

    return make


def _pretrained_available() -> bool:
    if os.environ.get("DISTILLLAB_SKIP_PRETRAINED") == "1":
        return False
    try:
        import timm

        timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True)
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def deit_small_pretrained():
    if not _pretrained_available():
        pytest.skip("pretrained DeiT-Small checkpoint not available")
    import timm

    return timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True).eval()


@pytest.fixture(autouse=True)
def _cpu_threads():
    torch.set_num_threads(4)
