"""Configuration system.

Responsibilities
----------------
* Load YAML files, resolving ``_base_`` includes (deep merge, later files win).
* Interpolate environment variables: ``${VAR}`` (error if unset) and ``${VAR:-default}``.
* Apply command-line overrides ``a.b.c=value`` (value parsed as YAML; list items by index:
  ``distillation.objectives.1.temperature=2.0``).
* Convert the merged mapping into typed dataclasses with explicit defaults; unknown keys and
  wrong types are rejected with the full dotted path in the error message.
* Cross-section validation (see :func:`validate_config`).

The *resolved* configuration (``to_dict(cfg)``) contains every default explicitly and is what
an experiment stores; re-running from it reproduces the experiment without the original files.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import re
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml


class ConfigError(ValueError):
    """Raised for invalid or incompatible configurations."""


# --------------------------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    name: str
    seed: int = 42
    description: str = ""
    tags: list[str] = field(default_factory=list)
    # Force deterministic kernels (slower on GPU). CPU runs are deterministic regardless.
    deterministic: bool = False


@dataclass
class TaskConfig:
    type: Literal["image_classification"] = "image_classification"


@dataclass
class TeacherConfig:
    provider: Literal["timm"] = "timm"
    architecture: str = "deit_small_patch16_224"
    pretrained: bool = True
    # Optional timm pretrained tag (e.g. "fb_in1k"); None = timm default tag for the architecture.
    pretrained_tag: Optional[str] = None
    # Optional local checkpoint (state_dict) loaded strictly instead of the timm weights,
    # e.g. a teacher fine-tuned on a new label space.
    checkpoint: Optional[str] = None
    frozen: bool = True
    num_classes: Optional[int] = None  # None = architecture default (1000 for ImageNet models)
    # Extra keyword arguments for timm.create_model (e.g. img_size/depth of a tiny test teacher).
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    # "dataset": restrict teacher logits to the dataset's teacher_class_indices (e.g. the 10
    # ImageNet classes of Imagenette). None: use all teacher logits.
    class_subset: Optional[Literal["dataset"]] = None


@dataclass
class InitializationConfig:
    # random | uniform_teacher_blocks | first_k | last_k | explicit | checkpoint
    strategy: Literal[
        "random", "uniform_teacher_blocks", "first_k", "last_k", "explicit", "checkpoint"
    ] = "random"
    # explicit strategy: student block i <- teacher block block_mapping[i] (zero-based indices)
    block_mapping: Optional[list[int]] = None
    # uniform_teacher_blocks variant, see distilllab.mapping.layers.uniform_mapping
    uniform_mode: Literal["linspace", "end_aligned", "start_aligned"] = "linspace"
    # checkpoint strategy: path to a student state_dict / DistillLab checkpoint
    checkpoint: Optional[str] = None
    # Which non-block teacher tensors are transferred for teacher-based strategies.
    transfer_embeddings: bool = True  # patch_embed, cls_token, pos_embed, reg_token
    transfer_final_norm: bool = True  # norm, fc_norm
    transfer_head: bool = True  # classifier (rows selected when teacher.class_subset is used)
    # What to do with a teacher tensor whose shape is incompatible with the student:
    # "error" (default) or "random" (keep random init; recorded in the init report).
    on_incompatible: Literal["error", "random"] = "error"
    # The model whose weights the teacher-based strategies copy. None (default): the distillation teacher.
    # Set it to start from one model and distil from another, e.g. blocks of DeiT-Tiny with DeiT-Base as the
    # teacher. It is loaded only for the copy and then released.
    source: Optional[TeacherConfig] = None


@dataclass
class StudentConfig:
    architecture: Literal["configurable_vit"] = "configurable_vit"
    image_size: int = 224
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    num_classes: int = 1000
    drop_rate: float = 0.0  # dropout before the classifier
    proj_drop_rate: float = 0.0  # dropout after attention/MLP projections
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0  # stochastic depth (linearly increasing over blocks, timm convention)
    class_token: bool = True
    global_pool: Literal["token", "avg", ""] = "token"
    pos_embed: Literal["learn", "none"] = "learn"
    no_embed_class: bool = False
    reg_tokens: int = 0
    pre_norm: bool = False
    final_norm: bool = True
    fc_norm: Optional[bool] = None
    norm_eps: float = 1e-6
    init_values: Optional[float] = None  # LayerScale; None = disabled (DeiT-S has none)
    initialization: InitializationConfig = field(default_factory=InitializationConfig)


@dataclass
class ObjectiveConfig:
    type: str
    weight: float = 1.0
    # Objective-specific hyperparameters (validated by the objective's constructor).
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DistillationConfig:
    objectives: list[ObjectiveConfig] = field(
        default_factory=lambda: [ObjectiveConfig(type="cross_entropy", weight=1.0)]
    )


@dataclass
class AugmentationConfig:
    scale: list[float] = field(default_factory=lambda: [0.08, 1.0])  # RandomResizedCrop scale
    ratio: list[float] = field(default_factory=lambda: [0.75, 1.3333333333])
    hflip: float = 0.5
    color_jitter: Optional[float] = None
    auto_augment: Optional[str] = None  # timm string, e.g. "rand-m9-mstd0.5-inc1"
    re_prob: float = 0.0  # random erasing


@dataclass
class PreprocessingConfig:
    # Must match the teacher's pretrained preprocessing (checked when a pretrained teacher is used).
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    interpolation: str = "bicubic"
    crop_pct: float = 0.9


@dataclass
class DatasetConfig:
    name: str = "synthetic"
    root: Optional[str] = None
    num_workers: int = 4
    # Hold-out fraction of the *training* split used as validation (model selection).
    # The dataset's official validation split is used only as the final test split.
    holdout_fraction: float = 0.1
    # Seed of the hold-out split and of sample limits; independent of experiment.seed so that all
    # runs of a campaign share identical splits.
    split_seed: int = 0
    limit_train: Optional[int] = None
    limit_val: Optional[int] = None
    limit_test: Optional[int] = None
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    # Synthetic dataset only
    synthetic: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizerConfig:
    type: Literal["adamw", "sgd"] = "adamw"
    learning_rate: float = 5e-4
    weight_decay: float = 0.05
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    momentum: float = 0.9  # sgd only
    # No weight decay for biases, norm weights, position embeddings and class tokens.
    exclude_norm_bias_from_wd: bool = True


@dataclass
class SchedulerConfig:
    type: Literal["cosine", "constant"] = "cosine"
    warmup_epochs: float = 0.0
    warmup_lr_init: float = 1e-6
    min_lr: float = 1e-6


@dataclass
class TrainingConfig:
    epochs: int = 1
    batch_size: int = 64
    eval_batch_size: Optional[int] = None  # default: batch_size
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    device: str = "auto"  # auto | cpu | cuda | cuda:N
    grad_accum_steps: int = 1
    clip_grad_norm: Optional[float] = None
    drop_last: bool = True
    eval_every: int = 1  # epochs
    log_every: int = 50  # optimizer steps
    max_steps_per_epoch: Optional[int] = None  # smoke tests only
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass
class BenchmarkConfig:
    enabled: bool = False
    batch_sizes: list[int] = field(default_factory=lambda: [1, 64])
    warmup_iters: int = 20
    iters: int = 100
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"


@dataclass
class EvaluationConfig:
    metrics: list[str] = field(default_factory=lambda: ["top1", "top5", "loss"])
    # Metric (on the validation split) that selects the "best" checkpoint.
    select_metric: str = "top1"
    # Evaluate the frozen teacher on val/test once (reference accuracy of the restricted teacher).
    evaluate_teacher: bool = True
    # Report student/teacher top-1 agreement during validation (needs a teacher).
    teacher_agreement: bool = True
    complexity: bool = True  # params, MACs, checkpoint size
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)


@dataclass
class OutputConfig:
    root: str = "experiments"
    save_checkpoints: bool = True
    save_best: bool = True
    save_resolved_config: bool = True
    tensorboard: bool = True


@dataclass
class Config:
    experiment: ExperimentConfig
    task: TaskConfig = field(default_factory=TaskConfig)
    teacher: Optional[TeacherConfig] = None
    student: StudentConfig = field(default_factory=StudentConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


# --------------------------------------------------------------------------------------------
# Generic dict -> dataclass conversion with strict type checking
# --------------------------------------------------------------------------------------------
def _type_name(tp: Any) -> str:
    return getattr(tp, "__name__", str(tp))


def _convert(value: Any, tp: Any, path: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if tp is Any:
        return value
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for a in args:
            if a is type(None):
                continue
            try:
                return _convert(value, a, path)
            except ConfigError as e:  # try next alternative
                errors.append(str(e))
        raise ConfigError(f"{path}: value {value!r} does not match {tp}: {'; '.join(errors)}")
    if origin is Literal:
        if value not in args:
            raise ConfigError(f"{path}: invalid value {value!r}; expected one of {list(args)}")
        return value
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return _from_dict(tp, value, path)
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        (item_tp,) = args or (Any,)
        return [_convert(v, item_tp, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return dict(value)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected a boolean, got {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{path}: unsupported schema type {_type_name(tp)}")


def _from_dict(cls: type, data: dict, path: str = "") -> Any:
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        where = path or "<root>"
        raise ConfigError(
            f"{where}: unknown key(s) {unknown}; allowed keys: {sorted(fields)}"
        )
    kwargs = {}
    for name, f in fields.items():
        sub = f"{path}.{name}" if path else name
        if name in data:
            kwargs[name] = _convert(data[name], hints[name], sub)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{sub}: required key is missing")
    return cls(**kwargs)


def to_dict(cfg: Any) -> dict:
    """Fully resolved, plain-python representation (every default explicit)."""
    return dataclasses.asdict(cfg)


# --------------------------------------------------------------------------------------------
# Loading: includes, env interpolation, overrides
# --------------------------------------------------------------------------------------------
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _interpolate_env(obj: Any, path: str = "") -> Any:
    if isinstance(obj, dict):
        return {k: _interpolate_env(v, f"{path}.{k}" if path else k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_interpolate_env(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, str):

        def repl(m: re.Match) -> str:
            var, default = m.group(1), m.group(2)
            if var in os.environ:
                return os.environ[var]
            if default is not None:
                return default
            raise ConfigError(
                f"{path}: environment variable ${{{var}}} is not set "
                f"(set it or use ${{{var}:-default}})"
            )

        new = _ENV_RE.sub(repl, obj)
        # A string that was *only* an interpolation is re-parsed so numbers/bools keep their type.
        if new != obj and _ENV_RE.fullmatch(obj):
            parsed = yaml.safe_load(new) if new != "" else None
            return parsed if not isinstance(parsed, (dict, list)) else new
        return new
    return obj


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_with_bases(path: str | Path, _stack: tuple = ()) -> dict:
    path = Path(path).resolve()
    if path in _stack:
        raise ConfigError(f"circular _base_ include: {' -> '.join(map(str, _stack + (path,)))}")
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    bases = data.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for b in bases:
        merged = deep_merge(merged, load_yaml_with_bases(path.parent / b, _stack + (path,)))
    return deep_merge(merged, data)


def apply_override(data: dict, override: str) -> None:
    if "=" not in override:
        raise ConfigError(f"override {override!r} must have the form key.path=value")
    key, raw = override.split("=", 1)
    value = yaml.safe_load(raw) if raw != "" else None
    parts = key.strip().split(".")
    node: Any = data
    for i, p in enumerate(parts[:-1]):
        nxt = parts[i + 1]
        if isinstance(node, list):
            idx = int(p)
            if idx >= len(node):
                raise ConfigError(f"override {key}: list index {idx} out of range")
            node = node[idx]
            continue
        if p not in node or node[p] is None:
            node[p] = [] if nxt.isdigit() else {}
        node = node[p]
    last = parts[-1]
    if isinstance(node, list):
        idx = int(last)
        if idx >= len(node):
            raise ConfigError(f"override {key}: list index {idx} out of range")
        node[idx] = value
    else:
        node[last] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    raw = load_yaml_with_bases(path)
    for o in overrides or []:
        apply_override(raw, o)
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> Config:
    raw = _interpolate_env(copy.deepcopy(raw))
    cfg = _from_dict(Config, raw)
    validate_config(cfg)
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False))


# --------------------------------------------------------------------------------------------
# Cross-section validation
# --------------------------------------------------------------------------------------------
TEACHER_INIT_STRATEGIES = {"uniform_teacher_blocks", "first_k", "last_k", "explicit"}


def validate_config(cfg: Config) -> None:
    # Local imports avoid import cycles (these modules import the schema).
    from distilllab.losses import objective_requires_teacher, validate_objective_config
    from distilllab.models.vit import validate_vit_config

    problems: list[str] = []
    try:
        validate_vit_config(cfg.student)
    except ConfigError as e:
        problems.append(str(e))

    for i, obj in enumerate(cfg.distillation.objectives):
        try:
            validate_objective_config(obj)
        except ConfigError as e:
            problems.append(f"distillation.objectives[{i}]: {e}")
    if not cfg.distillation.objectives:
        problems.append("distillation.objectives: at least one objective is required")

    needs_teacher = any(objective_requires_teacher(o.type) for o in cfg.distillation.objectives)
    init = cfg.student.initialization
    if needs_teacher and cfg.teacher is None:
        problems.append("a configured objective requires a teacher, but `teacher` is not set")
    if init.strategy in TEACHER_INIT_STRATEGIES and cfg.teacher is None and init.source is None:
        problems.append(f"student.initialization.strategy={init.strategy} requires a `teacher` "
                        "or `student.initialization.source`")
    if init.source is not None and init.strategy not in TEACHER_INIT_STRATEGIES:
        problems.append(f"student.initialization.source is set but strategy={init.strategy} copies no model weights")
    if init.strategy == "explicit" and init.block_mapping is None:
        problems.append("student.initialization.block_mapping is required for strategy=explicit")
    if init.strategy != "explicit" and init.block_mapping is not None:
        problems.append("student.initialization.block_mapping is only valid with strategy=explicit")
    if init.block_mapping is not None and len(init.block_mapping) != cfg.student.depth:
        problems.append(
            f"student.initialization.block_mapping has {len(init.block_mapping)} entries but "
            f"student.depth={cfg.student.depth}"
        )
    if init.strategy == "checkpoint" and not init.checkpoint:
        problems.append("student.initialization.checkpoint is required for strategy=checkpoint")

    if cfg.teacher is not None and cfg.teacher.provider == "timm" and not cfg.teacher.frozen:
        problems.append("teacher.frozen=false (online distillation) is not supported yet")

    t = cfg.training
    if t.epochs < 1:
        problems.append("training.epochs must be >= 1")
    if t.batch_size < 1 or t.grad_accum_steps < 1:
        problems.append("training.batch_size and training.grad_accum_steps must be >= 1")
    if t.clip_grad_norm is not None and t.clip_grad_norm <= 0:
        problems.append("training.clip_grad_norm must be > 0 or null")
    if t.scheduler.warmup_epochs < 0 or t.scheduler.warmup_epochs > t.epochs:
        problems.append("training.scheduler.warmup_epochs must be in [0, epochs]")
    if not (0.0 <= cfg.dataset.holdout_fraction < 1.0):
        problems.append("dataset.holdout_fraction must be in [0, 1)")
    if cfg.evaluation.select_metric not in ("top1", "top5", "loss"):
        problems.append("evaluation.select_metric must be one of top1, top5, loss")

    if problems:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(problems))
