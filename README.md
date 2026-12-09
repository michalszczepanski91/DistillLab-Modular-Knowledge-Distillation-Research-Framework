# DistillLab

A modular, configuration-driven research framework for **knowledge distillation (KD)** between
neural networks, starting with Vision Transformers for image classification (PyTorch + timm).

The current milestone (M0–M2) provides:

- configurable ViT students built from YAML (depth, width, heads, MLP ratio, patch size, resolution,
  dropout, stochastic depth, tokens, pooling, normalization, head), validated before construction;
- a pretrained DeiT-Small/16 teacher (timm `deit_small_patch16_224.fb_in1k`) with recorded provenance and checksums;
- student initialization strategies (random, uniform / first-K / last-K / explicit teacher blocks,
  checkpoint) with a per-tensor transfer report;
- modular objectives (cross-entropy, soft-target logit KD with T² scaling) behind a registry;
- one training engine for supervised training and KD (bf16/fp16/fp32, gradient accumulation and
  clipping, cosine schedule with warmup, best/last checkpoints, exact resume);
- self-contained, never-overwritten experiment directories with full provenance;
- evaluation (top-1/top-5, loss, teacher agreement), complexity (params, MACs) and latency/throughput benchmarking;
- result aggregation across runs and seeds.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design, [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)
for the methodology and [docs/RESULTS.md](docs/RESULTS.md) for measured results.

## Installation (Docker, recommended)

Everything runs in a container; nothing is installed on the host. One Dockerfile, two **hardware profiles**
that differ only in the CUDA build of PyTorch (torch 2.14.1, torchvision 0.29.1, timm 1.0.31, onnx and
onnxruntime are identical). Details, supported GPUs and comparability rules: [docs/HARDWARE.md](docs/HARDWARE.md).

| profile | CUDA | host driver | use for |
|---|---|---|---|
| `cu130` (default) | 13.0 | ≥ 580 | Jetson AGX Thor (validated), RTX 50xx, any RTX 20/30/40xx, A100 or H100 with a new driver |
| `cu126` | 12.6 | ≥ 525 (≥ 560 recommended) | A100, H100 and RTX 20/30/40xx servers with older drivers |

```bash
nvidia-smi                                     # shows the host driver version -> choose the profile
docker/build.sh cu130                          # or: docker/build.sh cu126   (image distilllab:<profile>)
export DISTILLLAB_PROFILE=cu130                # which image docker/run.sh uses (default cu130)
docker/run.sh python scripts/check_env.py      # GPU supported? native bf16? numerical self-test -> "ready": true
```

Requirements on the host: Docker and the NVIDIA Container Toolkit (desktop and server) or JetPack's NVIDIA
runtime (Jetson). `docker/run.sh` detects which one is present (`GPUS=auto`; `GPUS=none` for CPU only,
`GPUS='"device=0"'` to pick one GPU). It mounts the repository at `/workspace`, `$DATASET_ROOT` (default `./data`)
read-only at `/data`, and the Hugging Face cache (default `~/.cache/huggingface`) at `/hf-cache`. It runs as
your user, so the files it creates belong to you. With no arguments it opens a shell.

GPUs without native bf16 (RTX 20xx, T4, V100) are refused with a clear message: pass
`training.precision=fp16 evaluation.benchmark.precision=fp16`. Without Docker:
`pip install -e .[dev,logging,plots,onnx]` in a virtual environment.

## Data

| Dataset | Use | How to obtain |
|---|---|---|
| `synthetic` | Level A functional tests | generated, deterministic |
| `imagenette` | Level B pilot experiments | `mkdir -p data && cd data && curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz && tar xzf imagenette2-320.tgz` (archive sha256 `569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c`, measured 2026-12-07) |
| `imagenet1k` | Level C | not downloaded automatically (gated; accept the terms on the Hugging Face Hub with your own account, then `export HF_TOKEN=...` or `docker/run.sh hf auth login`). `docker/run.sh python scripts/prepare_imagenet.py --split validation` writes `data/imagenet/val/<wnid>/` (50,000 images, enough for evaluation); `--split train` adds the training images (~147 GB). Or place the official files at `$DATASET_ROOT/imagenet/{train,val}/<wnid>/` |

Datasets are never downloaded by the framework itself.

## Usage

```bash
# Run the tests (CPU tests run in about 1 minute; the pretrained-teacher test uses the cached DeiT-S weights)
docker/run.sh python -m pytest -q

# Level A smoke test: tiny ViT + tiny random teacher on synthetic data, on the CPU
docker/run.sh python scripts/train.py --config configs/experiments/smoke_synthetic.yaml

# Validate a config and show the resolved config and the init report, without training
docker/run.sh python scripts/train.py --config configs/experiments/imagenette_depth_sweep/d6_D.yaml --dry-run

# Train one condition, with command-line overrides
docker/run.sh python scripts/train.py --config configs/experiments/imagenette_depth_sweep/d6_D.yaml \
    experiment.seed=1 training.epochs=30

# Resume an interrupted run (from its last epoch-boundary checkpoint)
docker/run.sh python scripts/train.py --resume experiments/<name>/<run_id>

# Re-run an experiment from its stored resolved configuration
docker/run.sh python scripts/train.py --config experiments/<name>/<run_id>/config.resolved.yaml

# Reference accuracy of the frozen teacher (logits restricted to the dataset classes)
docker/run.sh python scripts/evaluate.py --config configs/experiments/imagenette_depth_sweep/d12_D.yaml --model teacher
# ImageNet-1k, evaluation only: teacher, and a student pruned to 6 blocks without fine-tuning
docker/run.sh python scripts/evaluate.py --config configs/experiments/imagenet1k_eval/deit_tiny.yaml --model teacher --split test
docker/run.sh python scripts/evaluate.py --config configs/experiments/imagenet1k_eval/deit_tiny.yaml --split test student.depth=6

# Evaluate a trained checkpoint
docker/run.sh python scripts/evaluate.py --run experiments/<name>/<run_id> --checkpoint best --split test

# Export trained students to ONNX (+ verification against PyTorch, test accuracy with onnxruntime,
# a README and a standalone predict_onnx.py for whoever receives the models)
docker/run.sh python scripts/export_onnx.py --root experiments --filter imagenette_d --eval-test --archive

# Inference benchmark (latency, throughput, peak memory, MACs)
docker/run.sh python scripts/benchmark.py --config configs/models/student_d6.yaml --batch-sizes 1 64 --precision bf16

# Generate the depth-sweep configs and run a campaign (one container per run; failures are recorded)
docker/run.sh python scripts/generate_sweep.py
SEEDS="0 1 2" scripts/run_campaign.sh configs/experiments/imagenette_depth_sweep/d6_{A,B,C,D}.yaml

# Aggregate runs into tables (mean ± std over seeds) and a figure
docker/run.sh python scripts/aggregate.py --root experiments --filter imagenette --plot
docker/run.sh python scripts/compare.py paired --filter imagenette_v2_ --out experiments/_aggregates/<name>  # mean ± std, paired differences
```

Overrides use dotted paths and YAML values: `student.depth=4`, `distillation.objectives.1.params.temperature=2.0`.

## Configuration

Experiment configs compose small files through `_base_` includes (deep merge, later files win):

```
configs/models/        teacher_deit_small.yaml, student_deit_small_base.yaml, student_d{12,8,6,4}.yaml
configs/datasets/      imagenette.yaml, imagenet1k.yaml
configs/distillation/  supervised.yaml, logit_kd.yaml
configs/experiments/   smoke_synthetic.yaml, imagenette_depth_sweep/{_recipe.yaml, d<depth>_<A|B|C|D>.yaml}
```

All options, with defaults and comments, are in the dataclasses in [distilllab/config.py](distilllab/config.py).
Unknown keys, wrong types and incompatible combinations are rejected with the dotted path of the problem.
`${VAR}` and `${VAR:-default}` read environment variables.

Classical KD, `L = (1 − α)·CE + α·T²·KL(p_t(T) ‖ p_s(T))`, is written as two objectives with weights
`1 − α` and `α`. The T² factor is applied inside `logit_kl`:

```yaml
distillation:
  objectives:
    - {type: cross_entropy, weight: 0.5}
    - {type: logit_kl, weight: 0.5, params: {temperature: 4.0}}
```

## Outputs

Each run gets its own directory, `experiments/<experiment.name>/<YYYYmmdd-HHMMSS>_s<seed>_<rand>/`. It is never reused.
It holds the original and resolved configs, provenance (git state, a source snapshot with its hash,
environment, hardware), the teacher checksum, the init report, per-step and per-epoch metrics (CSV and JSONL),
TensorBoard logs, checkpoints, the final metrics and the run status (running, completed, failed or interrupted).
See [distilllab/tracking/run.py](distilllab/tracking/run.py).

## Repository layout

```
distilllab/   config.py, runner.py, models/, adapters/, initialization/, mapping/, losses/,
              datasets/, training/, evaluation/, tracking/, cli/
configs/      YAML configurations
scripts/      CLI wrappers, sweep generator, campaign runner
tests/        pytest suite (CPU; one test uses the pretrained teacher)
docker/       Dockerfile, pinned requirements, run wrapper
docs/         architecture, protocol, roadmap, research log, results, limitations, references
experiments/  run outputs (git-ignored)
```

## License

Framework code: Apache-2.0. The DeiT-Small weights are Apache-2.0 (facebookresearch/deit, via timm).
Imagenette is distributed by fast.ai. Its images come from ImageNet and are subject to ImageNet's terms.
