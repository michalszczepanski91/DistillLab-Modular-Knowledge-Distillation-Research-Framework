"""Parameter, MAC/FLOP and size accounting.

Counting conventions (also in docs/EXPERIMENT_PROTOCOL.md):
* MACs are counted with ``torch.utils.flop_counter.FlopCounterMode`` for one forward pass at
  batch size 1, then FLOPs = 2 x MACs. Only matrix-multiplication-like ops are counted (linear,
  matmul/bmm, convolution, attention QK^T and AV). LayerNorm, GELU, softmax, residual additions,
  positional-embedding addition and dropout are NOT counted (they are O(N*C), < ~1-2 % for ViT-S).
* To make attention counting independent of the backend (the CPU fused SDPA kernel is not
  registered in FlopCounterMode), timm attention modules are temporarily switched to their
  explicit ``q @ k^T`` / ``attn @ v`` implementation while counting. The result is validated
  against :func:`analytic_vit_macs` in tests.
* Inference complexity covers the student only. Training complexity additionally includes the
  frozen teacher forward and any trainable alignment modules and is reported separately.
"""
from __future__ import annotations

import io
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


@contextmanager
def _explicit_attention(model: nn.Module):
    changed = []
    for m in model.modules():
        if hasattr(m, "fused_attn") and isinstance(m.fused_attn, bool):
            changed.append((m, m.fused_attn))
            m.fused_attn = False
    try:
        yield
    finally:
        for m, v in changed:
            m.fused_attn = v


@torch.no_grad()
def count_macs(model: nn.Module, input_shape: tuple[int, ...]) -> dict[str, Any]:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    x = torch.zeros((1, *input_shape), device=device)
    with _explicit_attention(model):
        counter = FlopCounterMode(display=False)
        with counter:
            model(x)
    model.train(was_training)
    flops = counter.get_total_flops()
    by_op = {str(k): v // 2 for k, v in counter.get_flop_counts().get("Global", {}).items()}
    return {"macs": flops // 2, "flops": flops, "macs_by_op": by_op,
            "convention": "FlopCounterMode, batch 1, matmul/conv/attention only, FLOPs=2*MACs"}


def analytic_vit_macs(image_size: int, patch_size: int, embed_dim: int, depth: int,
                      mlp_ratio: float, num_classes: int, in_chans: int = 3, num_prefix: int = 1) -> int:
    """Closed-form MACs of a standard ViT forward pass (same convention as :func:`count_macs`)."""
    p = (image_size // patch_size) ** 2
    n = p + num_prefix
    d = embed_dim
    h = int(round(d * mlp_ratio))
    patch = p * (in_chans * patch_size * patch_size) * d
    per_block = n * d * 3 * d + 2 * n * n * d + n * d * d + 2 * n * d * h
    head = d * num_classes
    return patch + depth * per_block + head


def checkpoint_size_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def model_complexity(model: nn.Module, input_shape: tuple[int, ...]) -> dict[str, Any]:
    macs = count_macs(model, input_shape)
    return {
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "state_dict_bytes_fp32": checkpoint_size_bytes(model),
        "macs": macs["macs"],
        "gmacs": macs["macs"] / 1e9,
        "flops": macs["flops"],
        "macs_by_op": macs["macs_by_op"],
        "counting_convention": macs["convention"],
        "input_shape": [1, *input_shape],
    }
