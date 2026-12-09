"""Objective interface and registry.

An objective declares
  * ``requires_teacher``                 whether a teacher forward pass is needed,
  * ``student_request()/teacher_request()`` which model outputs it needs (OutputRequest),
  * its hyper-parameters (constructor keyword arguments = YAML ``params``),
  * ``check_compatibility(student, teacher)`` raising ``ConfigError`` for unusable pairs,
  * ``forward(student_out, teacher_out, targets)`` returning a scalar (mean over the batch).
Its *unweighted* value is logged individually as ``loss/<name>``; the weight is applied by
:class:`~distilllab.losses.criterion.DistillationCriterion`.
New objectives (feature, attention, relation, ...) are added with ``@register_objective`` and
need no change to the training loop.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from distilllab.adapters.base import ModelAdapter, ModelOutput, OutputRequest
from distilllab.config import ConfigError, ObjectiveConfig

OBJECTIVES: dict[str, type["Objective"]] = {}


def register_objective(name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        if name in OBJECTIVES:
            raise KeyError(f"objective {name!r} already registered")
        cls.type_name = name
        OBJECTIVES[name] = cls
        return cls

    return deco


class Objective(nn.Module):
    type_name: str = "base"
    requires_teacher: bool = False

    def student_request(self) -> OutputRequest:
        return OutputRequest(logits=True)

    def teacher_request(self) -> Optional[OutputRequest]:
        return OutputRequest(logits=True) if self.requires_teacher else None

    def check_compatibility(self, student: ModelAdapter, teacher: Optional[ModelAdapter]) -> None:
        if self.requires_teacher and teacher is None:
            raise ConfigError(f"objective {self.type_name} requires a teacher")

    def hparams(self) -> dict[str, Any]:
        return {}

    def forward(
        self, student: ModelOutput, teacher: Optional[ModelOutput], targets: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError


def _get(name: str) -> type[Objective]:
    if name not in OBJECTIVES:
        raise ConfigError(f"unknown objective type {name!r}; available: {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]


def objective_requires_teacher(name: str) -> bool:
    return _get(name).requires_teacher


def validate_objective_config(cfg: ObjectiveConfig) -> None:
    cls = _get(cfg.type)
    if cfg.weight < 0:
        raise ConfigError(f"objective {cfg.type}: weight must be >= 0")
    sig = inspect.signature(cls.__init__)
    allowed = {k for k in sig.parameters if k != "self"}
    unknown = set(cfg.params) - allowed
    if unknown:
        raise ConfigError(f"objective {cfg.type}: unknown params {sorted(unknown)}; allowed: {sorted(allowed)}")
    try:
        cls(**cfg.params)  # constructor validates values
    except (TypeError, ValueError) as e:
        raise ConfigError(f"objective {cfg.type}: {e}") from e


def build_objective(cfg: ObjectiveConfig) -> Objective:
    validate_objective_config(cfg)
    return _get(cfg.type)(**cfg.params)
