"""Teacher -> student weight transfer with a complete, auditable report.

Every student tensor ends up in exactly one of the report categories:
  * ``transferred``  copied from a named teacher tensor (possibly a row subset for the head),
  * ``random``       kept at its (seeded) random initialization, with the reason,
  * ``checkpoint``   loaded from an independent student checkpoint.
Incompatible tensors raise :class:`IncompatibleWeightsError` unless the configuration explicitly
says ``on_incompatible: random``; they are never silently skipped.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

from distilllab.config import ConfigError, InitializationConfig
from distilllab.mapping.layers import first_k_mapping, last_k_mapping, uniform_mapping, validate_mapping


class IncompatibleWeightsError(RuntimeError):
    pass


EMBEDDING_KEYS = re.compile(r"^(patch_embed\.|cls_token$|pos_embed$|reg_token$)")
FINAL_NORM_KEYS = re.compile(r"^(norm\.|fc_norm\.)")
HEAD_KEYS = re.compile(r"^head\.")
BLOCK_KEY = re.compile(r"^blocks\.(\d+)\.(.+)$")


@dataclass
class TransferReport:
    strategy: str
    block_mapping: Optional[list[int]] = None  # student block i <- teacher block block_mapping[i]
    class_indices: Optional[list[int]] = None
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    unused_teacher_tensors: list[str] = field(default_factory=list)
    source_model: Optional[dict[str, Any]] = None  # provenance of the model the weights came from

    def add(self, key: str, status: str, numel: int, **info: Any) -> None:
        self.entries[key] = {"status": status, "numel": numel, **info}

    def summary(self) -> dict[str, Any]:
        tot = sum(e["numel"] for e in self.entries.values())
        by: dict[str, dict[str, int]] = {}
        for e in self.entries.values():
            s = by.setdefault(e["status"], {"tensors": 0, "numel": 0})
            s["tensors"] += 1
            s["numel"] += e["numel"]
        return {
            "strategy": self.strategy,
            "block_mapping": self.block_mapping,
            "total_tensors": len(self.entries),
            "total_numel": tot,
            "by_status": by,
            "fraction_numel_transferred": (by.get("transferred", {}).get("numel", 0) / tot) if tot else 0.0,
        }

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["summary"] = self.summary()
        return d


def resolve_block_mapping(
    cfg: InitializationConfig, teacher_depth: int, student_depth: int
) -> Optional[list[int]]:
    s = cfg.strategy
    if s == "uniform_teacher_blocks":
        m = uniform_mapping(teacher_depth, student_depth, cfg.uniform_mode)
    elif s == "first_k":
        m = first_k_mapping(teacher_depth, student_depth)
    elif s == "last_k":
        m = last_k_mapping(teacher_depth, student_depth)
    elif s == "explicit":
        m = list(cfg.block_mapping or [])
    else:
        return None
    try:
        validate_mapping(m, teacher_depth, student_depth)
    except ValueError as e:
        raise ConfigError(f"student.initialization: {e}") from e
    return m


def _group(key: str) -> str:
    if BLOCK_KEY.match(key):
        return "blocks"
    if EMBEDDING_KEYS.match(key):
        return "embeddings"
    if FINAL_NORM_KEYS.match(key):
        return "final_norm"
    if HEAD_KEYS.match(key):
        return "head"
    return "other"


@torch.no_grad()
def transfer_vit_weights(
    student: nn.Module,
    teacher: nn.Module,
    block_mapping: list[int],
    cfg: InitializationConfig,
    class_indices: Optional[Sequence[int]] = None,
) -> TransferReport:
    report = TransferReport(strategy=cfg.strategy, block_mapping=list(block_mapping),
                            class_indices=list(class_indices) if class_indices is not None else None)
    s_state = student.state_dict()
    t_state = teacher.state_dict()
    used: set[str] = set()
    enabled = {
        "blocks": True,
        "embeddings": cfg.transfer_embeddings,
        "final_norm": cfg.transfer_final_norm,
        "head": cfg.transfer_head,
        "other": True,
    }

    def incompatible(key: str, reason: str, numel: int) -> None:
        if cfg.on_incompatible == "random":
            report.add(key, "random", numel, reason=f"incompatible: {reason}")
        else:
            raise IncompatibleWeightsError(
                f"cannot transfer {key}: {reason}. Disable this transfer group "
                f"(student.initialization.transfer_*) or set on_incompatible: random explicitly."
            )

    for key, dst in s_state.items():
        g = _group(key)
        if not enabled[g]:
            report.add(key, "random", dst.numel(), reason=f"transfer of group '{g}' disabled by config")
            continue
        m = BLOCK_KEY.match(key)
        src_key = f"blocks.{block_mapping[int(m.group(1))]}.{m.group(2)}" if m else key
        if src_key not in t_state:
            incompatible(key, f"teacher has no tensor {src_key}", dst.numel())
            continue
        src = t_state[src_key]
        if g == "head" and class_indices is not None and src.shape != dst.shape:
            if src.dim() >= 1 and len(class_indices) == dst.shape[0] and src.shape[1:] == dst.shape[1:]:
                idx = torch.as_tensor(list(class_indices), dtype=torch.long, device=src.device)
                dst.copy_(src.index_select(0, idx))
                report.add(key, "transferred", dst.numel(), source=src_key,
                           transform="row_subset(class_indices)")
                used.add(src_key)
                continue
        if src.shape != dst.shape:
            incompatible(key, f"shape {tuple(src.shape)} (teacher {src_key}) != {tuple(dst.shape)}", dst.numel())
            continue
        dst.copy_(src)
        report.add(key, "transferred", dst.numel(), source=src_key)
        used.add(src_key)

    report.unused_teacher_tensors = sorted(set(t_state) - used)
    # state_dict() tensors share storage with parameters, but be explicit and safe:
    student.load_state_dict(s_state, strict=True)
    return report


def initialize_student(
    student: nn.Module,
    cfg: InitializationConfig,
    teacher: Optional[nn.Module] = None,
    class_indices: Optional[Sequence[int]] = None,
) -> TransferReport:
    """Apply the configured initialization strategy to an already (seeded) randomly built student."""
    if cfg.strategy == "random":
        rep = TransferReport(strategy="random")
        for k, v in student.state_dict().items():
            rep.add(k, "random", v.numel(), reason="strategy=random (timm default init)")
        return rep
    if cfg.strategy == "checkpoint":
        state = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        missing, unexpected = student.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise IncompatibleWeightsError(
                f"student checkpoint {cfg.checkpoint} does not match the configured student: "
                f"missing={missing}, unexpected={unexpected}"
            )
        rep = TransferReport(strategy="checkpoint")
        for k, v in student.state_dict().items():
            rep.add(k, "checkpoint", v.numel(), source=str(cfg.checkpoint))
        return rep
    if teacher is None:
        raise ConfigError(f"initialization strategy {cfg.strategy} needs a teacher")
    mapping = resolve_block_mapping(cfg, len(teacher.blocks), len(student.blocks))
    return transfer_vit_weights(student, teacher, mapping, cfg, class_indices)
