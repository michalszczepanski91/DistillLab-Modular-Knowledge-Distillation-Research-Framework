"""Pretrained teacher loading and provenance."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import timm
import torch
import torch.nn as nn

from distilllab.config import ConfigError, TeacherConfig


def load_teacher(cfg: TeacherConfig) -> nn.Module:
    """Create the teacher network (weights loaded, not yet frozen or moved to a device)."""
    if cfg.provider != "timm":
        raise ConfigError(f"unknown teacher provider {cfg.provider!r}")
    name = cfg.architecture + (f".{cfg.pretrained_tag}" if cfg.pretrained_tag else "")
    kwargs = dict(cfg.model_kwargs)
    if cfg.num_classes is not None:
        kwargs["num_classes"] = cfg.num_classes
    use_timm_weights = cfg.pretrained and cfg.checkpoint is None
    try:
        model = timm.create_model(name, pretrained=use_timm_weights, **kwargs)
    except RuntimeError as e:  # unknown model / download failure
        raise ConfigError(f"could not create teacher {name!r}: {e}") from e
    if cfg.checkpoint is not None:
        state = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise ConfigError(
                f"teacher checkpoint {cfg.checkpoint} does not match {name}: "
                f"missing={missing}, unexpected={unexpected}"
            )
    elif not cfg.pretrained:
        # A randomly initialized teacher is legitimate only for tests.
        pass
    return model


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def state_dict_sha256(model: nn.Module) -> str:
    """Format-independent hash of all parameters/buffers (sorted keys, fp32 CPU bytes)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def _cached_checkpoint_file(pretrained_cfg: dict) -> Optional[str]:
    hub_id = pretrained_cfg.get("hf_hub_id")
    if not hub_id:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        for fname in ("model.safetensors", "pytorch_model.bin"):
            p = try_to_load_from_cache(hub_id, fname)
            if isinstance(p, str):
                return p
    except Exception:  # provenance must never crash an experiment
        return None
    return None


def teacher_provenance(cfg: TeacherConfig, model: nn.Module) -> dict[str, Any]:
    pc = dict(getattr(model, "pretrained_cfg", {}) or {})
    info: dict[str, Any] = {
        "provider": cfg.provider,
        "architecture": cfg.architecture,
        "pretrained": cfg.pretrained,
        "pretrained_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in pc.items()},
        "timm_version": timm.__version__,
        "state_dict_sha256": state_dict_sha256(model),
    }
    if cfg.checkpoint:
        info["checkpoint_file"] = str(Path(cfg.checkpoint).resolve())
        info["checkpoint_file_sha256"] = sha256_file(cfg.checkpoint)
    elif cfg.pretrained:
        f = _cached_checkpoint_file(pc)
        if f:
            info["checkpoint_file"] = f
            info["checkpoint_file_sha256"] = sha256_file(f)
    return info
