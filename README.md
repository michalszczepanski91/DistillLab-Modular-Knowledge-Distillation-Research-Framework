# DistillLab

DistillLab makes Vision Transformers smaller and checks what that costs in accuracy and what it gains in speed.

We start from a pretrained **teacher**, DeiT-Small (384 channels) or DeiT-Tiny (192 channels), each with 12 blocks.
We build **students** with fewer blocks (8, 6 or 4) and train them in four ways:

| method | the student starts from… | and learns from… |
|---|---|---|
| A | random weights | the labels (cross-entropy) |
| B | the teacher's weights (a subset of its blocks) | the labels |
| C | random weights | the labels and the teacher's predictions (knowledge distillation, KD) |
| D | the teacher's weights | the labels and the teacher's predictions |

Every experiment is described by a YAML file and runs in Docker. Each run writes its own directory, which is never
overwritten. It holds the exact configuration, the code version, the hardware, the logs and the results, so every
number in [docs/RESULTS.md](docs/RESULTS.md) can be traced back to a run.

## What we know so far

All measured on a Jetson AGX Thor. Details, sources and caveats are in [docs/RESULTS.md](docs/RESULTS.md).

- **Starting from the teacher's weights matters most.** On Imagenette (10 ImageNet classes), B and D are 18–26
  points better than A and C at every depth.
- **KD on top of the teacher's weights (D vs B) helps only the smallest students.** It adds +0.7 points (Small) and
  +1.8 points (Tiny) at depth 4, and does little or slightly hurts at depths 6–8. B and D were trained with
  different learning rates, so this comparison is not yet clean.
- **Narrower beats shallower.** At the same compute, a Tiny student with more blocks is more accurate than a Small
  student with fewer blocks.
- **Pruning without training is not enough.** On ImageNet-1k, the teachers score 72.2 % (Tiny) and 79.9 %
  (Small). Students cut to 6 blocks and not retrained drop to 14 % and 28 %. Fine-tuning on ImageNet is the next
  step ([docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) §10).
- **Fine-tuning brings much of it back.** On an A100, a Tiny student with 4 blocks goes from 0.5 % to 56.6 % on
  ImageNet-1k after 30 epochs of fine-tuning (teacher: 72.2 %), with 38 % of the teacher's parameters.
- **On ImageNet, KD did not help that student, and a bigger teacher made it worse.** Trained with labels only (B)
  it reaches 56.6 %. Adding the predictions of its own teacher, DeiT-Tiny (72 %), gives 54.3 %; of DeiT-Base (82 %),
  52.6 %. Same starting weights, same learning rate, one run each. On Imagenette, where B and D had different
  learning rates, KD had helped this student.

## Getting started

You need Docker and the NVIDIA Container Toolkit, or JetPack on a Jetson. Nothing is installed on the host.

```bash
nvidia-smi                                   # driver >= 580: use cu130; older driver: use cu126
docker/build.sh cu130                        # builds the image distilllab:cu130 (about 5 minutes)
export DISTILLLAB_PROFILE=cu130              # tells docker/run.sh which image to use
docker/run.sh python scripts/check_env.py    # must print "ready": true
docker/run.sh python -m pytest -q            # all tests must pass (about 1 minute)
```

`docker/run.sh <command>` runs a command in the container. With no command, it opens a shell there. Inside the
container:

- the repository is at `/workspace`;
- the data (`./data`, or `$DATASET_ROOT`) is mounted read-only at `/data`;
- pretrained weights are cached in `~/.cache/huggingface`.

Files are created as your user, not as root. Supported GPUs and the two image profiles are described in
[docs/HARDWARE.md](docs/HARDWARE.md).

### On a shared server with many GPUs (e.g. A100)

Give each run one GPU and a fixed set of CPU cores:

```bash
GPUS=device=0 CPUSET=0-11  docker/run.sh python scripts/train.py --config <config.yaml>
GPUS=device=1 CPUSET=12-23 docker/run.sh python scripts/train.py --config <other config.yaml>
```

The container sees only that GPU and those cores, and the data loader never starts more workers than the cores
it has. For ImageNet training, use about 12 cores per run: the CPU decodes and augments every image, and with only
4 cores the GPU spends most of its time waiting. For evaluation, 4 cores are enough.

## Data

The framework never downloads a dataset by itself.

| dataset | used for | how to get it |
|---|---|---|
| `synthetic` | quick functional tests | generated on the fly |
| `imagenette` | small experiments (10 classes) | `mkdir -p data && cd data && curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz && tar xzf imagenette2-320.tgz` |
| `imagenet1k` | full-scale experiments (1000 classes) | see below |

ImageNet-1k is gated. You need your own Hugging Face account, with the dataset's terms accepted at
huggingface.co/datasets/ILSVRC/imagenet-1k, and your own token (`export HF_TOKEN=...` or
`docker/run.sh hf auth login`). Never commit the token. Then:

```bash
docker/run.sh python scripts/prepare_imagenet.py --split validation   # 50,000 images, ~6.7 GB, enough for evaluation
docker/run.sh python scripts/prepare_imagenet.py --split train        # 1.28 M images, ~147 GB, for training
```

This writes `data/imagenet/{val,train}/<class id>/*.JPEG` and a manifest with checksums. If you already have
ImageNet in that layout, put it there instead.

## Everyday commands

```bash
# Check a config without training: prints the resolved config and which weights come from the teacher
docker/run.sh python scripts/train.py --config configs/experiments/imagenette_depth_sweep_v2/d6_D.yaml --dry-run

# Train. Anything in the config can be changed on the command line
docker/run.sh python scripts/train.py --config configs/experiments/imagenette_depth_sweep_v2/d6_D.yaml experiment.seed=1

# Continue an interrupted run, or repeat a finished one exactly
docker/run.sh python scripts/train.py --resume experiments/<name>/<run_id>
docker/run.sh python scripts/train.py --config experiments/<name>/<run_id>/config.resolved.yaml

# Accuracy of the teacher, or of a student pruned to 6 blocks without training, on ImageNet-1k
docker/run.sh python scripts/evaluate.py --config configs/experiments/imagenet1k_eval/deit_tiny.yaml --model teacher --split test
docker/run.sh python scripts/evaluate.py --config configs/experiments/imagenet1k_eval/deit_tiny.yaml --split test student.depth=6

# Accuracy of a trained run
docker/run.sh python scripts/evaluate.py --run experiments/<name>/<run_id> --checkpoint best --split test

# Speed: latency, throughput, memory and compute of an architecture
docker/run.sh python scripts/benchmark.py --config configs/models/student_d6.yaml --batch-sizes 1 64 --precision bf16

# A campaign: many configs × seeds, one container per run; a failed run is recorded and the rest continue
SEEDS="1 2 3" scripts/run_campaign.sh configs/experiments/imagenette_depth_sweep_v2/d6_{A,B,C,D}.yaml

# Results tables: mean ± std over seeds, and paired differences between methods
docker/run.sh python scripts/aggregate.py --root experiments --filter imagenette --plot
docker/run.sh python scripts/compare.py paired --filter imagenette_v2_ --out experiments/_aggregates/<name>

# Export trained students to ONNX, checked against PyTorch, with a README and a small prediction script
docker/run.sh python scripts/export_onnx.py --root experiments --filter imagenette_v2_ --eval-test --archive
```

## Configuration

A config is built from small YAML files. `_base_` lists the files to start from, and later values win:

```
configs/models/        teachers (DeiT-Small, DeiT-Tiny) and students (depth 12/8/6/4)
configs/datasets/      imagenette, imagenet1k
configs/distillation/  supervised (labels only), logit_kd (labels + teacher)
configs/experiments/   complete experiments, one folder per campaign
```

Every option, with its default and an explanation, is in [distilllab/config.py](distilllab/config.py). A typo, a
wrong type or an impossible combination stops the run before it starts, with the path of the bad key.
`${VAR}` and `${VAR:-default}` read environment variables. On the command line, `student.depth=4` or
`distillation.objectives.1.params.temperature=2.0` overrides a value.

KD is written as a weighted sum of two losses. This is the one used in all our campaigns: half cross-entropy, half
the teacher-matching term at temperature 4.

```yaml
distillation:
  objectives:
    - {type: cross_entropy, weight: 0.5}
    - {type: logit_kl, weight: 0.5, params: {temperature: 4.0}}
```

## Where to read more

| document | what is in it |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | every measured result, with the run it comes from |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | how experiments are designed and compared, and campaign plans |
| [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) | dated diary of decisions, problems and fixes |
| [docs/ROADMAP.md](docs/ROADMAP.md) | what is done and what comes next |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | caveats you should know before trusting a number |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the code is organised and how to extend it |
| [docs/HARDWARE.md](docs/HARDWARE.md) | GPUs, Docker profiles, comparing results across machines |
| [AGENTS.md](AGENTS.md) | rules for anyone (person or AI agent) changing the code |

## Repository layout

```
distilllab/   the library: config, models, weight transfer, losses, datasets, training, evaluation, export
scripts/      command-line entry points (train, evaluate, benchmark, compare, export, prepare_imagenet)
configs/      YAML configurations
tests/        pytest suite (runs on the CPU)
docker/       Dockerfile, pinned package versions, build and run scripts
docs/         documentation (table above)
data/         datasets (not in git)
experiments/  run outputs (not in git)
exports/      exported ONNX models (not in git)
```

## License

The framework code is Apache-2.0. The DeiT-Small and DeiT-Tiny weights are Apache-2.0 (facebookresearch/deit,
loaded through timm). Imagenette is distributed by fast.ai. Its images, like ImageNet-1k's, are subject to
ImageNet's terms of use.
