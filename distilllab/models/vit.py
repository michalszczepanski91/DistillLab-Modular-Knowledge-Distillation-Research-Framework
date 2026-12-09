"""Configurable Vision Transformer students.

The student is an instance of timm's ``VisionTransformer`` (a reliable, maintained reference
implementation, also used by the DeiT teacher), built from explicit hyper-parameters rather than
a named variant. With identical hyper-parameters the student is architecturally identical to the
timm DeiT/ViT model, which is what makes exact teacher weight transfer and the depth-12
equivalence test meaningful.
"""
from __future__ import annotations

from functools import partial
from typing import Any

import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

from distilllab.config import ConfigError, StudentConfig


def validate_vit_config(cfg: StudentConfig) -> None:
    """Reject architecturally invalid student configurations before construction."""
    p: list[str] = []
    if cfg.depth < 1:
        p.append(f"student.depth must be >= 1 (got {cfg.depth})")
    if cfg.embed_dim < 1 or cfg.num_heads < 1:
        p.append("student.embed_dim and student.num_heads must be >= 1")
    elif cfg.embed_dim % cfg.num_heads != 0:
        p.append(
            f"student.embed_dim ({cfg.embed_dim}) must be divisible by student.num_heads "
            f"({cfg.num_heads})"
        )
    if cfg.patch_size < 1 or cfg.image_size < 1:
        p.append("student.patch_size and student.image_size must be >= 1")
    elif cfg.image_size % cfg.patch_size != 0:
        p.append(
            f"student.image_size ({cfg.image_size}) must be divisible by student.patch_size "
            f"({cfg.patch_size})"
        )
    if cfg.mlp_ratio <= 0:
        p.append("student.mlp_ratio must be > 0")
    elif abs(cfg.embed_dim * cfg.mlp_ratio - round(cfg.embed_dim * cfg.mlp_ratio)) > 1e-6:
        p.append("student.embed_dim * student.mlp_ratio must be an integer hidden size")
    if cfg.num_classes < 0:
        p.append("student.num_classes must be >= 0 (0 = no classifier head)")
    for name in ("drop_rate", "proj_drop_rate", "attn_drop_rate", "drop_path_rate"):
        v = getattr(cfg, name)
        if not (0.0 <= v < 1.0):
            p.append(f"student.{name} must be in [0, 1) (got {v})")
    if cfg.global_pool == "token" and not cfg.class_token:
        p.append("student.global_pool='token' requires student.class_token=true")
    if cfg.reg_tokens < 0:
        p.append("student.reg_tokens must be >= 0")
    if cfg.norm_eps <= 0:
        p.append("student.norm_eps must be > 0")
    if cfg.in_chans < 1:
        p.append("student.in_chans must be >= 1")
    if p:
        raise ConfigError("Invalid student architecture: " + "; ".join(p))


def build_student(cfg: StudentConfig) -> VisionTransformer:
    """Construct a randomly initialized student (timm default init; seed beforehand)."""
    validate_vit_config(cfg)
    if cfg.architecture != "configurable_vit":
        raise ConfigError(f"unknown student architecture {cfg.architecture!r}")
    return VisionTransformer(
        img_size=cfg.image_size,
        patch_size=cfg.patch_size,
        in_chans=cfg.in_chans,
        num_classes=cfg.num_classes,
        global_pool=cfg.global_pool,
        embed_dim=cfg.embed_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio,
        qkv_bias=cfg.qkv_bias,
        init_values=cfg.init_values,
        class_token=cfg.class_token,
        pos_embed=cfg.pos_embed,
        no_embed_class=cfg.no_embed_class,
        reg_tokens=cfg.reg_tokens,
        pre_norm=cfg.pre_norm,
        final_norm=cfg.final_norm,
        fc_norm=cfg.fc_norm,
        drop_rate=cfg.drop_rate,
        proj_drop_rate=cfg.proj_drop_rate,
        attn_drop_rate=cfg.attn_drop_rate,
        drop_path_rate=cfg.drop_path_rate,
        norm_layer=partial(nn.LayerNorm, eps=cfg.norm_eps),
    )


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def describe_vit(model: VisionTransformer) -> dict[str, Any]:
    """Architecture description stored with every experiment."""
    blk = model.blocks[0]
    return {
        "class": f"{type(model).__module__}.{type(model).__name__}",
        "depth": len(model.blocks),
        "embed_dim": model.embed_dim,
        "num_heads": blk.attn.num_heads,
        "mlp_hidden_dim": blk.mlp.fc1.out_features,
        "patch_size": list(model.patch_embed.patch_size),
        "image_size": list(model.patch_embed.img_size),
        "num_patches": model.patch_embed.num_patches,
        "num_prefix_tokens": model.num_prefix_tokens,
        "has_class_token": model.cls_token is not None,
        "global_pool": model.global_pool,
        "num_classes": model.num_classes,
        "norm_eps": float(model.norm.eps) if isinstance(model.norm, nn.LayerNorm) else None,
        "parameters": count_parameters(model),
    }
