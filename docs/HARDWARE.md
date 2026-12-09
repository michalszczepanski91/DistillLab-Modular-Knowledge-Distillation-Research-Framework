# Hardware portability

DistillLab's Python code has no hardware-specific paths. Everything hardware-dependent sits in the Docker
image (which CUDA build of PyTorch) and in `docker/run.sh` (how the GPU reaches the container).

## Profiles

| profile | PyTorch build | host driver | architectures |
|---|---|---|---|
| `cu130` (default) | torch 2.14.1+cu130 | ≥ 580 | x86_64 and aarch64 (SBSA) |
| `cu126` | torch 2.14.1+cu126 | ≥ 525 (CUDA 12 minor-version compatibility; ≥ 560 recommended) | x86_64 and aarch64 (SBSA) |

Both profiles use the same versions of every other package (`docker/requirements.txt`). The wheels bundle
the CUDA libraries, so the host needs only the NVIDIA driver and the container toolkit.

| GPU | compute capability | profile | bf16 | status |
|---|---|---|---|---|
| Jetson AGX Thor | 11.0 | cu130 | yes | **validated** (all 2026-12-07 results) |
| A100 | 8.0 | cu126 or cu130 | yes | expected to work, **not yet verified** |
| H100 / GH200 | 9.0 | cu126 or cu130 | yes | expected to work, not verified |
| RTX 30xx / A-series workstation | 8.6 | cu126 or cu130 | yes | expected to work, not verified |
| RTX 40xx / L4 / L40 | 8.9 | cu126 or cu130 | yes | expected to work, not verified |
| RTX 50xx (Blackwell) | 12.0 | **cu130 only** | yes | expected to work, not verified |
| RTX 20xx / T4 | 7.5 | check `check_env.py` | **no**: use fp16 | not verified |
| Jetson AGX Orin | 8.7 | neither (needs a JetPack 6 PyTorch build) | yes | not supported by these profiles |

"Expected" means the GPU's architecture is in the build's architecture list or binary-compatible with an entry
in it. `scripts/check_env.py` checks this on the actual machine and refuses otherwise. Measured on Thor:
the aarch64 cu130 build compiles for sm_80/90/100/110/120 and the aarch64 cu126 build for sm_80/90. On Thor
the cu126 image correctly reports `"ready": false` (sm_110 not supported).

## On a new machine (e.g. an RTX workstation or an A100 server)

```bash
nvidia-smi                                   # 1. driver version: >= 580 -> cu130, otherwise cu126
docker/build.sh cu126                        # 2. build the image (~5 min, ~6 GB)
export DISTILLLAB_PROFILE=cu126
docker/run.sh python scripts/check_env.py    # 3. must print "ready": true
docker/run.sh python -m pytest -q            # 4. all tests must pass
# 5. data and weights: copy data/imagenette2-320 (or download it, see README) and let the first run
#    download the DeiT-S weights into ~/.cache/huggingface
docker/run.sh python scripts/train.py --config configs/experiments/imagenette_depth_sweep/d6_D.yaml
```

On a multi-GPU server, give each run one GPU and its own CPU cores. Training uses a single GPU.

```bash
GPUS=device=0 CPUSET=0-11  docker/run.sh python scripts/train.py --config <a.yaml>
GPUS=device=1 CPUSET=12-23 docker/run.sh python scripts/train.py --config <b.yaml>
```

The CPU decodes and augments every training image. With the ImageNet augmentation, Thor's cores load
641 img/s with 4 cores, 1,653 with 8 and 2,802 with 14 (measured 2026-12-09). We use 12 cores per training run,
so that the GPU is not left waiting. 4 cores are enough for evaluation. The data loader caps its worker count
at the number of cores the container may use.

## What is checked at run time

- **Architecture**: `check_device_support` (`distilllab/training/precision.py`) raises an error if the GPU is not
  supported by the installed PyTorch build. PyTorch on its own only warns and then fails later with an obscure
  kernel error.
- **Precision**: bf16 on a GPU without native bf16 raises an error with the fix. The precision is never
  changed silently, because the resolved config must record what really ran.
- **Provenance**: each run stores the GPU name, compute capability, memory, driver, docker image and profile,
  torch and CUDA versions (`provenance.json`).

## Comparability across hardware

Different GPUs use different kernels (cuBLAS, cuDNN and SDPA variants, TF32 policy), so results are **not
bit-identical** across hardware, even with the same seed. Rules:

1. Never mix hardware inside one comparison. `scripts/aggregate.py` groups by `hardware` and `precision`,
   so runs from an A100 and a Thor are never averaged together.
2. Expected differences are of the size of seed-to-seed noise. A campaign repeated on another GPU is a
   *replication*, and should agree within the seed std, not exactly.
3. Latency and throughput belong to the hardware. Always report them with the GPU, precision, batch size and runtime.
4. Batch size and gradient accumulation: a recipe written for a large GPU may not fit a small one. Keep the
   effective batch (`batch_size × grad_accum_steps`) constant, e.g. `training.batch_size=64
   training.grad_accum_steps=2` instead of 128, and record it. Memory use of the pilot recipe (depth 12 KD,
   batch 128, bf16) has not been measured separately yet. RTX cards with 8–12 GB may need accumulation.

## Not covered yet

- No x86_64 image has been built or run here: this machine is aarch64 and has no x86 emulation. The x86 wheels
  exist on the PyTorch index (verified 2026-12-07) and the Dockerfile has no architecture-specific steps.
- Multi-GPU (DDP) training.
- AMD and Apple GPUs, which would need ROCm or MPS profiles. CPU-only use works with either image (`GPUS=none`).
