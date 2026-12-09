# AGENTS.md: instructions for autonomous coding agents

Read this file first, then docs/ARCHITECTURE.md, docs/EXPERIMENT_PROTOCOL.md, the latest entries of
docs/RESEARCH_LOG.md, and docs/KNOWN_LIMITATIONS.md. The project must be continuable without any
conversation history. Keep these documents current.

## Environment

- **Work inside Docker** (the maintainer prefers this to installing on the host). Use `docker/run.sh <cmd>`, with the
  image built by `docker/build.sh <profile>` (`cu130` default, `cu126` for older drivers; docs/HARDWARE.md).
  Do not install packages on the host or into system Python. On a new machine, run `scripts/check_env.py` first.
- **Hardware-neutral code.** No GPU-specific code paths in `distilllab/`. Hardware differences go in docker profiles.
  Unsupported GPU or precision combinations fail explicitly (`check_device_support`), never silently fall back.
- Host: NVIDIA Jetson AGX Thor (aarch64, L4T R39.2.1, driver 595.78, 122 GB unified memory, GPU sm_110).
  The image uses PyTorch 2.14.1+cu130 wheels from download.pytorch.org (SBSA), which work on Thor.
- Pretrained weights come from the Hugging Face cache mounted at `/hf-cache`. Datasets are mounted read-only at `/data`
  (`DATASET_ROOT`).
- Never download large datasets (ImageNet) and never launch long or expensive campaigns without the maintainer's approval.
  Short pilots on the local GPU are fine.

## Commands

```bash
docker/run.sh python -m pytest -q                         # must pass before any commit
docker/run.sh python scripts/train.py --config <yaml> [k=v ...]
docker/run.sh python scripts/train.py --config <yaml> --dry-run
docker/run.sh python scripts/train.py --resume <run_dir>
docker/run.sh python scripts/aggregate.py --filter <substr> --plot
docker/run.sh python scripts/compare.py select-lr|paired --filter <prefix> --out experiments/_aggregates/<name>   # campaign analysis
docker/run.sh python scripts/check_env.py                 # GPU / profile / bf16 readiness
docker/run.sh python scripts/prepare_imagenet.py --split validation   # gated: needs the user's HF token; never commit it
GPUS=device=0 CPUSET=0-11 docker/run.sh ...               # shared multi-GPU server: one GPU, 12 cores per run
docker/run.sh python scripts/export_onnx.py --runs <run_dir> [...] --eval-test   # ONNX bundle in exports/onnx/
```

## Rules

1. **Configuration-driven.** Experiment changes (depth, init, objectives, weights, dataset, hyper-parameters) go in YAML,
   not Python. New options go in the dataclasses in `distilllab/config.py`, with a default and a comment, and are
   validated there or in the owning module.
2. **Extension points, not loop edits.** New objectives: `@register_objective` in `distilllab/losses/`. They declare
   `requires_teacher`, `student_request()`/`teacher_request()` and `check_compatibility()`. New datasets:
   `@register_dataset`. New architectures: a `ModelAdapter` subclass. The training engine (`distilllab/training/engine.py`)
   must stay independent of architecture and objective.
3. **Indexing is zero-based** for blocks and hidden states everywhere (`distilllab/mapping/layers.py`). The
   initialization mapping and the feature-distillation mapping are configured separately and never shared implicitly.
4. **Never silently ignore incompatibilities.** Shape mismatches in weight transfer raise, unless the config says
   `on_incompatible: random`, and then they are reported. Logit KD between different label spaces is refused. Features
   are never silently reshaped, truncated or interpolated.
5. **Teacher**: frozen, always in eval mode (`FrozenTeacher`), forward under `no_grad`, never in the optimizer. Tests
   enforce this.
6. **Scientific integrity.** Never invent or approximate results. Report only what is in run directories, and cite
   run ids. Label claims as measured, derived, estimate, hypothesis or assumption. Do not compare methods across
   different recipes, splits or budgets. Use several seeds for final claims.
7. **Never overwrite or edit** existing run directories in `experiments/`. Failed and interrupted runs remain as
   evidence. Aggregations go to new directories.
8. **No code changes during a campaign.** Runs of one comparison must share the same `source_sha256`
   (provenance.json). If code changes, record it in RESEARCH_LOG.md and rerun the affected conditions.
9. Validation/test splits are never used for optimization. `val` (held out from the training split) is for model
   selection. `test` (the official validation split) is for final reporting only.
10. Add tests with every feature. Numerical tests must check values, not only that the code runs.
11. Exported models are fp32 ONNX named `vit-<width>-d<depth>_<init>_<objectives>_<dataset><classes>_s<seed>.onnx`,
    self-describing (metadata_props: architecture, training method, classes, preprocessing, source run, accuracy) and
    are verified against PyTorch before they are shared. Bundles go to `exports/` (git-ignored) and are never overwritten.
12. Commit only when the maintainer asks. Do not commit `data/` or `experiments/` (they are git-ignored).

## Where things are

| Concern | Location |
|---|---|
| Config schema, loading, validation | `distilllab/config.py` |
| Wiring of an experiment | `distilllab/runner.py` |
| Student ViT / teacher loading | `distilllab/models/vit.py`, `distilllab/models/teacher.py` |
| Output interface, adapters, frozen teacher | `distilllab/adapters/` |
| Layer mappings | `distilllab/mapping/layers.py` |
| Weight transfer and report | `distilllab/initialization/transfer.py` |
| Objectives and registry | `distilllab/losses/` |
| Datasets and splits | `distilllab/datasets/` |
| Engine, optimizer, checkpoints | `distilllab/training/` |
| Metrics, MACs, benchmark | `distilllab/evaluation/` |
| Run directories, provenance, logs | `distilllab/tracking/` |
| ONNX export, verification, shareable bundle | `distilllab/deployment/`, `distilllab/cli/export_onnx.py` |
| Docker profiles, GPU detection | `docker/build.sh`, `docker/run.sh`, docs/HARDWARE.md |
