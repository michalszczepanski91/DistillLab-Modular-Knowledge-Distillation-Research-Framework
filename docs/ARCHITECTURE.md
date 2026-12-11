# Architecture

## Data flow of one experiment

```
YAML (+ _base_ includes, ${ENV}, CLI overrides)
   │  distilllab/config.py: typed dataclasses, defaults, validation
   ▼
runner.build_components()
   ├─ datasets.build_dataset()   → DatasetBundle(train, val, test, num_classes, teacher_class_indices)
   ├─ models.load_teacher()      → timm model, provenance (sha256 of file and state_dict)
   ├─ models.build_student()     → timm VisionTransformer from explicit hyper-parameters (seeded)
   ├─ initialization.initialize_student() → TransferReport (every tensor: transferred, random or checkpoint)
   ├─ adapters: TimmViTAdapter(student), FrozenTeacher(TimmViTAdapter(teacher, class_indices))
   └─ losses.DistillationCriterion.from_config() + check_compatibility()
   ▼
training.engine.Trainer.fit()   (same loop for supervised training and KD)
   ▼
final evaluation (best checkpoint on test), complexity, benchmark → final_metrics.json
```

## Components and their contracts

| # | Responsibility | Module | Contract |
|---|---|---|---|
| 1 | Model construction / pretrained loading | `models/teacher.py`, `models/vit.py` | `load_teacher(TeacherConfig) -> nn.Module`; `build_student(StudentConfig) -> VisionTransformer` |
| 2 | Student architecture config | `config.StudentConfig`, `models.vit.validate_vit_config` | invalid geometry is rejected before construction |
| 3 | Student initialization | `initialization/transfer.py` | `initialize_student(student, InitializationConfig, teacher, class_indices) -> TransferReport` |
| 4 | Intermediate feature extraction | `adapters/` | `adapter(x, OutputRequest) -> ModelOutput`; only what is requested is computed |
| 5 | Layer mapping | `mapping/layers.py` | zero-based lists, `mapping[s] = t` |
| 6 | Representation alignment | (Phase 2) | trainable modules owned by objectives, i.e. by the criterion, and therefore optimized and checkpointed |
| 7 | Objectives | `losses/` | registry, `Objective` interface, `DistillationCriterion` |
| 8 | Training / optimization | `training/` | `Trainer`, `build_optimizer`, `build_scheduler`, checkpoints |
| 9 | Datasets / preprocessing | `datasets/` | registry, `DatasetBundle`, fixed split protocol |
| 10 | Evaluation / benchmarking | `evaluation/` | `evaluate`, `model_complexity`, `benchmark_inference` |
| 11 | Experiment management | `tracking/`, `cli/` | `Run` directories, provenance, metric logs, aggregation |
| 12 | Deployment / export | `deployment/onnx_export.py`, `cli/export_onnx.py` | `export_onnx(model, path, image_size)`: fp32, opset 18, input `pixel_values` [N,3,H,W], output `logits` [N,C], dynamic batch; `verify_onnx` compares against PyTorch |

## Key design decisions

**Students are timm `VisionTransformer` instances built from explicit hyper-parameters.** The teacher
(`deit_small_patch16_224`) is the same class, so a 12-block student with the teacher's weights is the
teacher: the outputs are bit-identical in fp32 (`tests/test_mapping_init.py::test_depth12_equivalence_pretrained_deit_small`).
We reuse timm's attention, MLP, patch embedding and fused SDPA kernels instead of reimplementing them.
`norm_eps` is explicit (1e-6, the timm and DeiT value) because a mismatch would break the equivalence silently.

**Initialization is separate from distillation.** `student.initialization` controls only the initial weights.
By default the teacher-based strategies copy from the distillation teacher; `student.initialization.source` names
another model to copy from (e.g. start from DeiT-Tiny blocks and distil from DeiT-Base). That model is loaded only
for the copy, and its provenance is stored in `init_report.json` (`source_model`).
The objectives never see it. Groups of tensors can be switched off (`transfer_embeddings`,
`transfer_final_norm`, `transfer_head`). Strategies that use the teacher record the block mapping, the source
of every student tensor, and the teacher tensors left unused. When the teacher's logits are restricted
to a class subset, the head is transferred by selecting the matching rows. A 12-block student initialized
from the teacher then reproduces the restricted teacher exactly (tested).

**Output requests.** Objectives declare what they need (`OutputRequest(logits, hidden_states, attentions)`).
The criterion merges the requests, and the adapter computes only those outputs. With logits only, the adapter calls
the unmodified timm forward, which keeps fused attention. Hidden states come from timm's `forward_intermediates`
(raw block outputs, prefix tokens included, `NLC`). Attention maps are not implemented. A future implementation
must not disable fused attention unless maps are requested. The adapter interface does not assume class tokens,
blocks or attention: `num_prefix_tokens`, `has_class_token` and `num_blocks` are properties of each adapter.

**Frozen teacher.** `FrozenTeacher` sets `requires_grad=False`, overrides `train()` so the teacher stays in eval mode,
and runs forward under `torch.no_grad()`. We use `no_grad`, not `inference_mode`, so teacher tensors can be used
inside the student's autograd graph. The engine refuses an optimizer that contains teacher parameters.

**Label spaces.** `logit_kl.check_compatibility` refuses student and teacher outputs of different sizes.
For datasets whose classes are a subset of ImageNet-1k (Imagenette), `teacher.class_subset: dataset` selects
the matching teacher logits. The KD target is then the teacher's distribution renormalized over those classes.
The indices come from the dataset's wnid folder names via `timm.data.ImageNetInfo`, never from a hard-coded list.

**One engine for every condition.** Supervised training and KD differ only in the criterion. The data order,
augmentation, schedule, precision and evaluation are identical. The teacher is queried during training only if
an objective needs it. Teacher agreement is still measured at validation in every run that configures a teacher,
so it is available for baselines A and B too.

**Reproducibility.** Seeds: `experiment.seed` seeds python, numpy and torch. The student is built after a re-seed,
so its random initialization does not depend on teacher loading. The training sampler's generator is re-seeded
at each epoch with `seed * 1_000_003 + epoch`, which also fixes the per-epoch worker seeds. Data splits use a
separate `dataset.split_seed`, shared by every run of a campaign. `last.pt` holds the model, criterion, optimizer,
scheduler, grad scaler, counters, best metric and RNG states (python, numpy, torch, cuda). Resuming at an epoch
boundary is bit-exact on the CPU (tested, with dropout and stochastic depth on).

**Logging without synchronization stalls.** Per-step loss components, the gradient norm and the sample counts
accumulate on the device. The host reads them, and checks the loss is finite, every `log_every` optimizer steps
and at the end of each epoch.

**Provenance does not need git.** Every run stores a tarball of the framework source and its sha256, plus the
git commit and dirty state when they exist, the pip freeze, versions and hardware. This holds even for uncommitted code.

## Extension points

| To add | Do this |
|---|---|
| A distillation objective (feature, attention, relation…) | subclass `Objective`, decorate with `@register_objective("name")`, declare requests and compatibility. Trainable parts (alignment projections) are submodules of the objective, so they are optimized (`build_optimizer([student, criterion])`), checkpointed (`criterion.state_dict()`) and counted in `training_complexity`. |
| A dataset | function decorated with `@register_dataset("name")` returning a `DatasetBundle` |
| An architecture | `ModelAdapter` subclass, plus a builder for students or a provider for teachers |
| A mapping strategy | function in `mapping/` and a value in the `Literal` of the config |
| A metric | `evaluation/metrics.py` |
| Distributed training | the engine already uses a seeded sampler generator and has no global state. Add a `DistributedSampler` with `set_epoch` and wrap the student in DDP. Losses are per-batch means. |
| Export / TensorRT / energy | ONNX export exists (`deployment/`). TensorRT engines and energy measurement go in the same package, using `evaluation/benchmark.py`'s protocol (M6). |
| A hardware platform | a docker profile in `docker/build.sh` (a CUDA build of the same torch version); `check_device_support` and `scripts/check_env.py` validate it (docs/HARDWARE.md) |

## Indexing conventions

- Blocks and hidden states are **zero-based**. Hidden state `i` is the raw output of `model.blocks[i]`, before the final norm.
- Hidden states are `(N, L, C)` tensors, with the prefix tokens (class and register tokens) first.
  `ModelOutput.cls_token(i)` and `ModelOutput.patch_tokens(i)` split them.
- A mapping `m` has the student's length: student block `s` ↔ teacher block `m[s]`.
