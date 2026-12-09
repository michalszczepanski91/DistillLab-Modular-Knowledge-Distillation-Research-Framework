"""Classification evaluation loop."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from distilllab.adapters.base import FrozenTeacher, ModelAdapter, OutputRequest
from distilllab.training.precision import autocast_context


def topk_correct(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 5)) -> dict[int, torch.Tensor]:
    maxk = min(max(ks), logits.shape[-1])
    pred = logits.topk(maxk, dim=-1).indices
    hit = pred.eq(targets[:, None])
    return {k: hit[:, : min(k, maxk)].any(dim=-1).sum() for k in ks}


@torch.no_grad()
def evaluate(
    model: ModelAdapter | FrozenTeacher,
    loader: DataLoader,
    device: torch.device,
    precision: str = "fp32",
    teacher: Optional[FrozenTeacher] = None,
) -> dict[str, float]:
    """Top-1/top-5 accuracy (%), mean CE loss, optional top-1 agreement with a teacher (%).

    Accumulates on-device and synchronizes once at the end. top5 is reported only when the
    label space has more than 5 classes.
    """
    was_training = model.training
    model.eval()
    n = torch.zeros((), device=device, dtype=torch.long)
    c1 = torch.zeros_like(n)
    c5 = torch.zeros_like(n)
    agree = torch.zeros_like(n)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    num_classes = None
    req = OutputRequest(logits=True)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context(device, precision):
            logits = model(x, req).logits
            t_logits = teacher(x, req).logits if teacher is not None else None
        logits = logits.float()
        num_classes = logits.shape[-1]
        loss_sum += F.cross_entropy(logits, y, reduction="sum").double()
        hits = topk_correct(logits, y)
        c1 += hits[1]
        c5 += hits[5]
        n += y.numel()
        if t_logits is not None:
            agree += (logits.argmax(-1) == t_logits.argmax(-1)).sum()
    model.train(was_training)
    total = int(n.item())
    if total == 0:
        raise ValueError("evaluation loader is empty")
    res = {"top1": 100.0 * c1.item() / total, "loss": loss_sum.item() / total, "num_samples": total}
    if num_classes is not None and num_classes > 5:
        res["top5"] = 100.0 * c5.item() / total
    if teacher is not None:
        res["teacher_agreement"] = 100.0 * agree.item() / total
    return res
