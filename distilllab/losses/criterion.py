"""Weighted combination of objectives: L = sum_i w_i * L_i.

The classical KD reference  L = (1 - a) * CE + a * T^2 * KL  is expressed as two objectives with
weights (1 - a) and a; the T^2 factor lives inside ``logit_kl``.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from distilllab.adapters.base import ModelAdapter, ModelOutput, OutputRequest
from distilllab.config import ObjectiveConfig
from distilllab.losses.base import Objective, build_objective


class DistillationCriterion(nn.Module):
    def __init__(self, objectives: Sequence[Objective], weights: Sequence[float], names: Sequence[str]):
        super().__init__()
        if len(set(names)) != len(names):
            raise ValueError(f"objective names must be unique: {list(names)}")
        self.objectives = nn.ModuleList(objectives)
        self.weights = [float(w) for w in weights]
        self.names = list(names)

    @classmethod
    def from_config(cls, cfgs: Sequence[ObjectiveConfig]) -> "DistillationCriterion":
        objs, weights, names, seen = [], [], [], {}
        for c in cfgs:
            objs.append(build_objective(c))
            weights.append(c.weight)
            n = seen.get(c.type, 0)
            seen[c.type] = n + 1
            names.append(c.type if n == 0 else f"{c.type}_{n}")
        return cls(objs, weights, names)

    @property
    def requires_teacher(self) -> bool:
        return any(o.requires_teacher for o in self.objectives)

    def student_request(self) -> OutputRequest:
        return OutputRequest.merge_all([o.student_request() for o in self.objectives])

    def teacher_request(self) -> Optional[OutputRequest]:
        reqs = [r for o in self.objectives if (r := o.teacher_request()) is not None]
        return OutputRequest.merge_all(reqs) if reqs else None

    def check_compatibility(self, student: ModelAdapter, teacher: Optional[ModelAdapter]) -> None:
        for o in self.objectives:
            o.check_compatibility(student, teacher)

    def describe(self) -> list[dict]:
        return [
            {"name": n, "type": o.type_name, "weight": w, "params": o.hparams()}
            for n, o, w in zip(self.names, self.objectives, self.weights)
        ]

    def forward(
        self, student: ModelOutput, teacher: Optional[ModelOutput], targets: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Returns (total weighted loss, {name: unweighted detached component})."""
        total = None
        comps: dict[str, torch.Tensor] = {}
        for n, o, w in zip(self.names, self.objectives, self.weights):
            v = o(student, teacher, targets)
            comps[n] = v.detach()
            total = w * v if total is None else total + w * v
        return total, comps
