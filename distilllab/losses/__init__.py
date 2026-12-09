"""Modular training/distillation objectives."""
from distilllab.losses.base import (
    OBJECTIVES,
    Objective,
    build_objective,
    objective_requires_teacher,
    register_objective,
    validate_objective_config,
)
from distilllab.losses.criterion import DistillationCriterion
from distilllab.losses import logit  # noqa: F401  (registers objectives)

__all__ = [
    "OBJECTIVES",
    "Objective",
    "register_objective",
    "build_objective",
    "objective_requires_teacher",
    "validate_objective_config",
    "DistillationCriterion",
]
