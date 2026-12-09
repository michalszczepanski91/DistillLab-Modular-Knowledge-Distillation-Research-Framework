"""Phase 1 objectives: supervised cross-entropy and soft-target logit distillation."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from distilllab.adapters.base import ModelAdapter, ModelOutput
from distilllab.config import ConfigError
from distilllab.losses.base import Objective, register_objective


@register_objective("cross_entropy")
class CrossEntropyObjective(Objective):
    """Supervised cross-entropy with hard labels (mean over the batch, computed in fp32)."""

    requires_teacher = False

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        self.label_smoothing = float(label_smoothing)

    def hparams(self):
        return {"label_smoothing": self.label_smoothing}

    def forward(self, student: ModelOutput, teacher: Optional[ModelOutput], targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(student.logits.float(), targets, label_smoothing=self.label_smoothing)


def kd_kl_div(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float,
              scale_by_t2: bool = True) -> torch.Tensor:
    """T^2 * KL(p_teacher(T) || p_student(T)), averaged over the batch (classical KD, Hinton et al.).

    Computed in fp32 from log-probabilities on both sides (``log_target=True``), which is
    numerically stable for very confident teachers. ``reduction='batchmean'`` gives the true KL
    per sample (sum over classes, mean over samples); ``'mean'`` would wrongly divide by #classes.
    The T^2 factor keeps gradient magnitudes comparable across temperatures.
    """
    t = float(temperature)
    log_ps = F.log_softmax(student_logits.float() / t, dim=-1)
    log_pt = F.log_softmax(teacher_logits.float() / t, dim=-1)
    kl = F.kl_div(log_ps, log_pt, reduction="batchmean", log_target=True)
    return kl * (t * t) if scale_by_t2 else kl


@register_objective("logit_kl")
class LogitKLObjective(Objective):
    """Soft-target distillation: T^2 * KL(p_t(T) || p_s(T)).

    Requires identical label spaces: the (possibly class-subset) teacher logits and the student
    logits must have the same number of classes in the same order.
    """

    requires_teacher = True

    def __init__(self, temperature: float = 4.0, scale_by_t2: bool = True):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = float(temperature)
        self.scale_by_t2 = bool(scale_by_t2)

    def hparams(self):
        return {"temperature": self.temperature, "scale_by_t2": self.scale_by_t2}

    def check_compatibility(self, student: ModelAdapter, teacher: Optional[ModelAdapter]) -> None:
        super().check_compatibility(student, teacher)
        ns, nt = student.num_outputs(), teacher.num_outputs()
        if ns != nt:
            raise ConfigError(
                f"logit_kl: student has {ns} classes but teacher has {nt}. Logit distillation "
                "between different label spaces is not allowed: restrict the teacher with "
                "teacher.class_subset (when the dataset classes are a subset of the teacher's), or "
                "fine-tune the teacher on the target label space first."
            )

    def forward(self, student: ModelOutput, teacher: Optional[ModelOutput], targets: torch.Tensor) -> torch.Tensor:
        return kd_kl_div(student.logits, teacher.logits, self.temperature, self.scale_by_t2)
