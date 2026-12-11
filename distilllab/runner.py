"""Experiment orchestration: config -> data, teacher, student, init, criterion -> train -> evaluate.

This is the only place where the components are wired together; each component stays usable on
its own (see tests/).
"""
from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from distilllab.adapters import FrozenTeacher, TimmViTAdapter
from distilllab.config import Config, ConfigError, to_dict
from distilllab.datasets import DatasetBundle, build_dataset
from distilllab.evaluation.complexity import count_parameters, model_complexity
from distilllab.evaluation.metrics import evaluate
from distilllab.initialization import TransferReport, initialize_student
from distilllab.losses import DistillationCriterion
from distilllab.models import build_student, describe_vit, load_teacher, teacher_provenance
from distilllab.tracking.logger import MetricsLogger
from distilllab.tracking.run import Run
from distilllab.training.checkpoint import load_checkpoint
from distilllab.training.engine import Trainer, batches_and_steps
from distilllab.training.optim import build_optimizer, build_scheduler
from distilllab.training.precision import check_device_support, make_grad_scaler, resolve_device

log = logging.getLogger(__name__)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


@dataclass
class Components:
    """Everything an experiment needs; returned by :func:`build_components` (also used by tests)."""

    cfg: Config
    device: torch.device
    data: DatasetBundle
    student: TimmViTAdapter
    teacher: Optional[FrozenTeacher]
    criterion: DistillationCriterion
    init_report: TransferReport
    class_indices: Optional[list[int]]
    teacher_info: Optional[dict[str, Any]]


def _check_teacher_preprocessing(cfg: Config, teacher_model: torch.nn.Module) -> None:
    if cfg.dataset.name == "synthetic" or not cfg.teacher.pretrained:
        return
    pc = getattr(teacher_model, "pretrained_cfg", {}) or {}
    pp = cfg.dataset.preprocessing
    for key, ours in (("mean", pp.mean), ("std", pp.std)):
        theirs = pc.get(key)
        if theirs is not None and any(abs(a - b) > 1e-6 for a, b in zip(ours, theirs)):
            raise ConfigError(
                f"dataset.preprocessing.{key}={ours} differs from the teacher's pretrained {key}={list(theirs)}"
            )
    t_size = pc.get("input_size")
    if t_size is not None and t_size[-1] != cfg.student.image_size:
        raise ConfigError(
            f"teacher expects {t_size[-1]}px inputs but student.image_size={cfg.student.image_size}; the teacher "
            "and student share the same input batch"
        )


def build_components(cfg: Config) -> Components:
    seed = cfg.experiment.seed
    seed_everything(seed, cfg.experiment.deterministic)
    device = resolve_device(cfg.training.device)
    check_device_support(device, cfg.training.precision)
    if cfg.evaluation.benchmark.enabled:
        check_device_support(device, cfg.evaluation.benchmark.precision)
    data = build_dataset(cfg.dataset, cfg.student.image_size)

    def subset(tcfg) -> Optional[list[int]]:
        if tcfg.class_subset != "dataset":
            return None
        if data.teacher_class_indices is None:
            raise ConfigError(f"class_subset=dataset but dataset {cfg.dataset.name!r} "
                              "defines no mapping to the teacher label space")
        return list(data.teacher_class_indices)

    teacher_model, class_indices, teacher_info = None, None, None
    if cfg.teacher is not None:
        teacher_model = load_teacher(cfg.teacher)
        _check_teacher_preprocessing(cfg, teacher_model)
        class_indices = subset(cfg.teacher)
        teacher_info = {**teacher_provenance(cfg.teacher, teacher_model),
                        "architecture_description": describe_vit(teacher_model),
                        "class_subset_indices": class_indices}

    # Re-seed so the student's random init does not depend on teacher loading / dataset RNG use.
    torch.manual_seed(seed)
    student_model = build_student(cfg.student)
    source_cfg = cfg.student.initialization.source
    if source_cfg is None:  # copy from the distillation teacher
        init_report = initialize_student(student_model, cfg.student.initialization, teacher_model, class_indices)
    else:  # copy from a separate model, loaded only for this
        source_model = load_teacher(source_cfg)
        init_report = initialize_student(student_model, cfg.student.initialization, source_model, subset(source_cfg))
        init_report.source_model = teacher_provenance(source_cfg, source_model)
        del source_model

    student = TimmViTAdapter(student_model).to(device)
    teacher = FrozenTeacher(TimmViTAdapter(teacher_model, class_indices)).to(device) if teacher_model else None
    if student.num_outputs() != data.num_classes:
        raise ConfigError(f"student.num_classes={student.num_outputs()} but dataset {cfg.dataset.name!r} "
                          f"has {data.num_classes} classes")
    criterion = DistillationCriterion.from_config(cfg.distillation.objectives).to(device)
    criterion.check_compatibility(student, teacher.adapter if teacher is not None else None)
    return Components(cfg, device, data, student, teacher, criterion, init_report, class_indices, teacher_info)


def usable_cpus() -> int:
    """Cores this process may run on (respects docker --cpuset-cpus / taskset), not the host total."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def make_loader(ds, batch_size: int, num_workers: int, device: torch.device, *, train: bool,
                generator: Optional[torch.Generator] = None, drop_last: bool = False) -> DataLoader:
    cap = usable_cpus()
    if num_workers > cap:
        log.warning("dataset.num_workers=%d but only %d CPU cores are usable; using %d workers",
                    num_workers, cap, cap)
        num_workers = cap
    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=drop_last and train,
                      num_workers=num_workers, pin_memory=device.type == "cuda",
                      generator=generator, worker_init_fn=_seed_worker, persistent_workers=False)


def run_experiment(cfg: Config, run: Run, resume: bool = False) -> dict[str, Any]:
    c = build_components(cfg)
    t = cfg.training
    if c.data.train is None:
        raise ConfigError(f"dataset {cfg.dataset.name!r} has no train split under its root; it can be evaluated "
                          "(scripts/evaluate.py) but not trained on")
    if not resume:
        run.write_json("dataset.json", {"name": cfg.dataset.name, "num_classes": c.data.num_classes,
                                        "class_names": c.data.class_names, **c.data.info})
        run.write_json("student.json", describe_vit(c.student.model))
        run.write_json("init_report.json", c.init_report.to_dict())
        run.write_json("objectives.json", c.criterion.describe())
        if c.teacher_info is not None:
            run.write_json("teacher.json", c.teacher_info)

    gen = torch.Generator()
    train_loader = make_loader(c.data.train, t.batch_size, cfg.dataset.num_workers, c.device, train=True,
                               generator=gen, drop_last=t.drop_last)
    ebs = t.eval_batch_size or t.batch_size
    val_loader = make_loader(c.data.val, ebs, cfg.dataset.num_workers, c.device, train=False) if c.data.val else None
    test_loader = make_loader(c.data.test, ebs, cfg.dataset.num_workers, c.device, train=False) if c.data.test else None

    # Reference accuracy of the (restricted) frozen teacher, measured once per run.
    if c.teacher is not None and cfg.evaluation.evaluate_teacher and not (run.path / "teacher_eval.json").exists():
        te = {}
        for split, ld in (("val", val_loader), ("test", test_loader)):
            if ld is not None:
                te[split] = evaluate(c.teacher, ld, c.device, t.precision)
        run.write_json("teacher_eval.json", te)

    optimizer = build_optimizer([c.student, c.criterion], t.optimizer)
    trainer_kwargs = dict(
        student=c.student, teacher=c.teacher, criterion=c.criterion, optimizer=optimizer,
        scaler=make_grad_scaler(c.device, t.precision), train_loader=train_loader, train_generator=gen,
        val_loader=val_loader, cfg=t, eval_cfg=cfg.evaluation, device=c.device, seed=cfg.experiment.seed,
        logger=MetricsLogger(run.metrics_dir, run.path / "tensorboard" if cfg.output.tensorboard else None),
        checkpoint_dir=run.ckpt_dir, save_checkpoints=cfg.output.save_checkpoints, save_best=cfg.output.save_best,
        extra_checkpoint={"run_id": run.run_id, "config": to_dict(cfg)},
    )
    _, steps_per_epoch = batches_and_steps(len(train_loader), t)
    scheduler = build_scheduler(optimizer, t.scheduler, t.optimizer.learning_rate, steps_per_epoch, t.epochs)
    trainer = Trainer(scheduler=scheduler, **trainer_kwargs)

    if resume:
        ckpt = load_checkpoint(run.ckpt_dir / "last.pt")
        trainer.load_state_dict(ckpt)
        run.set_status("running", event="resumed", resumed_from_epoch=ckpt["epoch"])

    try:
        trainer.fit()
    finally:
        trainer.logger.close()

    # ---------------------------------------------------------------- final evaluation
    final: dict[str, Any] = {"run_id": run.run_id, "epochs": t.epochs, "global_steps": trainer.state.global_step,
                             "best_epoch": trainer.state.best_epoch, "best_val_metric": trainer.state.best_metric,
                             "select_metric": cfg.evaluation.select_metric}
    best_path = run.ckpt_dir / "best.pt"
    last_metrics_src = "last"
    evaluated = {}
    if test_loader is not None or val_loader is not None:
        evaluated["last"] = {}
        for split, ld in (("val", val_loader), ("test", test_loader)):
            if ld is not None:
                evaluated["last"][split] = evaluate(c.student, ld, c.device, t.precision, teacher=c.teacher)
        if best_path.exists():
            c.student.model.load_state_dict(load_checkpoint(best_path)["model"])
            evaluated["best"] = {}
            for split, ld in (("val", val_loader), ("test", test_loader)):
                if ld is not None:
                    evaluated["best"][split] = evaluate(c.student, ld, c.device, t.precision, teacher=c.teacher)
            last_metrics_src = "best"
    final["evaluation"] = evaluated
    final["reported_checkpoint"] = last_metrics_src
    if cfg.evaluation.complexity:
        input_shape = (cfg.student.in_chans, cfg.student.image_size, cfg.student.image_size)
        final["student_complexity"] = model_complexity(c.student.model, input_shape)
        final["training_complexity"] = {
            "student_trainable_parameters": count_parameters(c.student, trainable_only=True),
            "criterion_trainable_parameters": count_parameters(c.criterion, trainable_only=True),
            "teacher_parameters_frozen": count_parameters(c.teacher) if c.teacher is not None else 0,
            "teacher_forward_in_training": c.criterion.requires_teacher,
        }
        if c.teacher is not None:
            final["teacher_complexity"] = model_complexity(c.teacher.adapter.model, input_shape)
    if cfg.evaluation.benchmark.enabled:
        from distilllab.evaluation.benchmark import benchmark_inference

        b = cfg.evaluation.benchmark
        final["benchmark"] = benchmark_inference(
            c.student.model, (cfg.student.in_chans, cfg.student.image_size, cfg.student.image_size),
            b.batch_sizes, c.device, b.precision, b.warmup_iters, b.iters)
    run.write_json("final_metrics.json", final)
    return final
