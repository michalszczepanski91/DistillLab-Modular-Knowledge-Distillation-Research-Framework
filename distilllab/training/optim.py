"""Optimizer and per-step learning-rate schedule construction."""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn

from distilllab.config import OptimizerConfig, SchedulerConfig


def param_groups(modules: Iterable[nn.Module], weight_decay: float, exclude_norm_bias: bool) -> list[dict]:
    decay, no_decay, seen = [], [], set()
    for mod in modules:
        skip = set(getattr(mod, "no_weight_decay", lambda: set())())  # timm: pos_embed, cls_token...
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            short = name.split(".")[-1]
            if exclude_norm_bias and (p.ndim <= 1 or name in skip or short in skip):
                no_decay.append(p)
            else:
                decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_optimizer(modules: list[nn.Module], cfg: OptimizerConfig) -> torch.optim.Optimizer:
    groups = param_groups(modules, cfg.weight_decay, cfg.exclude_norm_bias_from_wd)
    if cfg.type == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=tuple(cfg.betas))
    if cfg.type == "sgd":
        return torch.optim.SGD(groups, lr=cfg.learning_rate, momentum=cfg.momentum, nesterov=True)
    raise ValueError(cfg.type)


def lr_factor(step: int, total_steps: int, warmup_steps: int, base_lr: float, cfg: SchedulerConfig) -> float:
    """Multiplicative LR factor for optimizer step ``step`` (0-based, applied before the step)."""
    if warmup_steps > 0 and step < warmup_steps:
        lr = cfg.warmup_lr_init + (base_lr - cfg.warmup_lr_init) * step / warmup_steps
        return lr / base_lr
    if cfg.type == "constant":
        return 1.0
    t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    t = min(max(t, 0.0), 1.0)
    lr = cfg.min_lr + 0.5 * (base_lr - cfg.min_lr) * (1 + math.cos(math.pi * t))
    return lr / base_lr


def build_scheduler(optimizer, cfg: SchedulerConfig, base_lr: float, steps_per_epoch: int, epochs: int):
    total = steps_per_epoch * epochs
    warm = int(round(cfg.warmup_epochs * steps_per_epoch))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, total, warm, base_lr, cfg)
    )
