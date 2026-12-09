"""Architecture- and objective-agnostic training engine.

The engine only knows about:
  * a student :class:`ModelAdapter` (trainable),
  * an optional :class:`FrozenTeacher` (queried only if the criterion needs it),
  * a :class:`DistillationCriterion` producing (total loss, components),
  * an optimizer/scheduler/grad-scaler, data loaders, and logging/checkpoint sinks.
Supervised training and distillation run through *exactly* the same code path; the only
difference is whether the criterion requests teacher outputs.

Reproducibility: the training sampler's generator is re-seeded at every epoch from
(experiment seed, epoch), so data order and worker augmentation seeds depend only on the epoch.
Together with the RNG states stored in ``last.pt``, resuming from an epoch boundary reproduces an
uninterrupted run (bit-exactly on CPU; GPU kernels may add non-determinism unless
``experiment.deterministic`` is set). Mid-epoch resumption is not supported.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
from torch.utils.data import DataLoader

from distilllab.adapters.base import FrozenTeacher, ModelAdapter
from distilllab.config import EvaluationConfig, TrainingConfig
from distilllab.evaluation.metrics import evaluate
from distilllab.losses.criterion import DistillationCriterion
from distilllab.training.checkpoint import CHECKPOINT_FORMAT, atomic_save, rng_state, set_rng_state
from distilllab.training.precision import autocast_context


class NonFiniteLossError(RuntimeError):
    pass


def epoch_seed(seed: int, epoch: int) -> int:
    return seed * 1_000_003 + epoch


@dataclass
class TrainerState:
    epoch: int = 0  # number of completed epochs
    global_step: int = 0  # optimizer steps
    best_metric: Optional[float] = None
    best_epoch: Optional[int] = None


def batches_and_steps(num_batches: int, cfg: TrainingConfig) -> tuple[int, int]:
    """(micro-batches, optimizer steps) per epoch."""
    if num_batches == 0:
        raise ValueError("training loader is empty (dataset smaller than batch_size with drop_last?)")
    if cfg.max_steps_per_epoch is not None:
        num_batches = min(num_batches, cfg.max_steps_per_epoch * cfg.grad_accum_steps)
    return num_batches, math.ceil(num_batches / cfg.grad_accum_steps)


class Trainer:
    def __init__(
        self,
        *,
        student: ModelAdapter,
        teacher: Optional[FrozenTeacher],
        criterion: DistillationCriterion,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        train_loader: DataLoader,
        train_generator: torch.Generator,
        val_loader: Optional[DataLoader],
        cfg: TrainingConfig,
        eval_cfg: EvaluationConfig,
        device: torch.device,
        seed: int,
        logger=None,
        checkpoint_dir=None,
        save_checkpoints: bool = True,
        save_best: bool = True,
        extra_checkpoint: Optional[dict[str, Any]] = None,
        on_epoch_end: Optional[Callable[[int, dict], None]] = None,
    ):
        self.student, self.teacher, self.criterion = student, teacher, criterion
        self.optimizer, self.scheduler, self.scaler = optimizer, scheduler, scaler
        self.train_loader, self.train_generator, self.val_loader = train_loader, train_generator, val_loader
        self.cfg, self.eval_cfg, self.device, self.seed = cfg, eval_cfg, device, seed
        self.logger, self.checkpoint_dir = logger, checkpoint_dir
        self.save_checkpoints, self.save_best = save_checkpoints, save_best
        self.extra_checkpoint = extra_checkpoint or {}
        self.on_epoch_end = on_epoch_end
        self.state = TrainerState()

        self.use_teacher = criterion.requires_teacher
        if self.use_teacher and teacher is None:
            raise ValueError("criterion requires a teacher but none was given")
        self.s_req = criterion.student_request()
        self.t_req = criterion.teacher_request()
        self.trainable = [p for g in optimizer.param_groups for p in g["params"]]
        if teacher is not None and any(p.requires_grad for p in teacher.parameters()):
            raise RuntimeError("teacher parameters must be frozen")
        teacher_ids = {id(p) for p in teacher.parameters()} if teacher is not None else set()
        if any(id(p) in teacher_ids for p in self.trainable):
            raise RuntimeError("teacher parameters must not be in the optimizer")

        self.batches_per_epoch, self.steps_per_epoch = batches_and_steps(len(train_loader), cfg)

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "epoch": self.state.epoch,
            "global_step": self.state.global_step,
            "best_metric": self.state.best_metric,
            "best_epoch": self.state.best_epoch,
            "model": self.student.model.state_dict(),
            "criterion": self.criterion.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": rng_state(),
            **self.extra_checkpoint,
        }

    def load_state_dict(self, ckpt: dict[str, Any]) -> None:
        self.student.model.load_state_dict(ckpt["model"])
        self.criterion.load_state_dict(ckpt["criterion"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.state = TrainerState(ckpt["epoch"], ckpt["global_step"], ckpt["best_metric"], ckpt["best_epoch"])
        set_rng_state(ckpt["rng"])

    # ------------------------------------------------------------------ loop
    def fit(self) -> list[dict]:
        history = []
        for epoch in range(self.state.epoch, self.cfg.epochs):
            row = self.train_one_epoch(epoch)
            is_last = epoch + 1 == self.cfg.epochs
            if self.val_loader is not None and ((epoch + 1) % self.cfg.eval_every == 0 or is_last):
                val = self.validate()
                row.update({f"val_{k}": v for k, v in val.items()})
                self._update_best(epoch, val)
            self.state.epoch = epoch + 1
            if self.logger:
                self.logger.log("epochs", row, step=epoch + 1)
            if self.save_checkpoints and self.checkpoint_dir is not None:
                atomic_save(self.state_dict(), self.checkpoint_dir / "last.pt")
            history.append(row)
            if self.on_epoch_end:
                self.on_epoch_end(epoch, row)
        return history

    def _update_best(self, epoch: int, val: dict) -> None:
        key = self.eval_cfg.select_metric
        v = val.get(key)
        if v is None:
            return
        better = (self.state.best_metric is None or
                  (v < self.state.best_metric if key == "loss" else v > self.state.best_metric))
        if better:
            self.state.best_metric, self.state.best_epoch = v, epoch + 1
            if self.save_best and self.checkpoint_dir is not None:
                atomic_save({"format": CHECKPOINT_FORMAT, "epoch": epoch + 1, "model": self.student.model.state_dict(),
                             "criterion": self.criterion.state_dict(), "val": val, **self.extra_checkpoint},
                            self.checkpoint_dir / "best.pt")

    def validate(self) -> dict[str, float]:
        teacher = self.teacher if (self.eval_cfg.teacher_agreement and self.teacher is not None) else None
        return evaluate(self.student, self.val_loader, self.device, self.cfg.precision, teacher=teacher)

    def train_one_epoch(self, epoch: int) -> dict[str, Any]:
        cfg, dev = self.cfg, self.device
        self.student.train()
        self.criterion.train()
        self.train_generator.manual_seed(epoch_seed(self.seed, epoch))
        accum = cfg.grad_accum_steps
        nb = self.batches_per_epoch

        zero = lambda: torch.zeros((), device=dev, dtype=torch.float64)  # noqa: E731
        ep_sums = {n: zero() for n in ["total", *self.criterion.names]}
        win_sums = {n: zero() for n in ep_sums}
        ep_correct, ep_n, win_n = zero(), 0, 0
        win_gnorm, win_steps = zero(), 0
        nonfinite = torch.zeros((), device=dev, dtype=torch.bool)
        t0 = time.perf_counter()
        win_t0 = t0

        self.optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(self.train_loader):
            if i >= nb:
                break
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            group_start = (i // accum) * accum
            group_size = min(accum, nb - group_start)
            with autocast_context(dev, cfg.precision):
                s_out = self.student(x, self.s_req)
                t_out = self.teacher(x, self.t_req) if self.use_teacher else None
                loss, comps = self.criterion(s_out, t_out, y)
            self.scaler.scale(loss / group_size).backward()

            bs = y.shape[0]
            nonfinite |= ~torch.isfinite(loss.detach())
            for n, v in (("total", loss.detach()), *comps.items()):
                ep_sums[n] += v.double() * bs
                win_sums[n] += v.double() * bs
            if s_out.logits is not None:
                ep_correct += (s_out.logits.detach().argmax(-1) == y).sum()
            ep_n += bs
            win_n += bs

            if (i + 1) % accum == 0 or i + 1 == nb:
                self.scaler.unscale_(self.optimizer)
                max_norm = cfg.clip_grad_norm if cfg.clip_grad_norm is not None else float("inf")
                gnorm = torch.nn.utils.clip_grad_norm_(self.trainable, max_norm)
                win_gnorm += gnorm.double()
                win_steps += 1
                lr = self.optimizer.param_groups[0]["lr"]
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.state.global_step += 1

                if self.state.global_step % cfg.log_every == 0 or i + 1 == nb:
                    if bool(nonfinite.item()):
                        raise NonFiniteLossError(f"non-finite loss at epoch {epoch + 1}, step {self.state.global_step}")
                    now = time.perf_counter()
                    row = {"epoch": epoch + 1, "step": self.state.global_step, "lr": lr,
                           **{f"loss_{n}": (s / win_n).item() for n, s in win_sums.items()},
                           "grad_norm": (win_gnorm / max(win_steps, 1)).item(),
                           "img_per_s": win_n / max(now - win_t0, 1e-9)}
                    if self.logger:
                        self.logger.log("train_steps", row, step=self.state.global_step)
                    win_sums = {n: zero() for n in win_sums}
                    win_n, win_gnorm, win_steps, win_t0 = 0, zero(), 0, now

        if bool(nonfinite.item()):
            raise NonFiniteLossError(f"non-finite loss in epoch {epoch + 1}")
        dt = time.perf_counter() - t0
        return {
            "epoch": epoch + 1,
            "step": self.state.global_step,
            "lr_end": self.optimizer.param_groups[0]["lr"],
            **{f"train_loss_{n}": (s / ep_n).item() for n, s in ep_sums.items()},
            "train_top1": 100.0 * ep_correct.item() / ep_n,
            "epoch_time_s": dt,
            "train_img_per_s": ep_n / dt,
        }
