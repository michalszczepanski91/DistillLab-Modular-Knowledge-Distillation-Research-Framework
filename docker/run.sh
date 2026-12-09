#!/usr/bin/env bash
# Run a command inside the DistillLab container.
#
#   docker/run.sh python scripts/train.py --config configs/experiments/smoke_synthetic.yaml
#   docker/run.sh pytest -q
#   docker/run.sh            # interactive shell
#
# Mounts:   repository -> /workspace (read-write; experiments/ are written here)
#           $DATASET_ROOT (default: <repo>/data) -> /data (read-only)
#           $HF_CACHE (default: ~/.cache/huggingface) -> /hf-cache (pretrained teacher weights)
# The container runs as the calling user, so files it creates are owned by you, not root.
# Environment: DISTILLLAB_PROFILE (default cu130; see docker/build.sh), IMAGE (default distilllab:<profile>),
#              GPUS (auto | all | none | a device list like "device=0,1"; default auto),
#              CPUSET (CPU cores the container may use, e.g. "0-3"; default: all). On a shared multi-GPU server:
#                GPUS=device=0 CPUSET=0-11 docker/run.sh python scripts/train.py ...
#              (ImageNet training needs about 12 cores per run to keep the GPU busy; evaluation needs 4.)
#              The data loader never starts more workers than the cores it may use (distilllab/runner.py).
#              DOCKER_EXTRA_ARGS (extra `docker run` args),
#              HF_HUB_OFFLINE (default 0; set 1 to forbid downloads once the cache is populated),
#              HF_TOKEN (passed through only when set on the host; gated datasets such as ImageNet-1k).
#              `docker/run.sh hf auth login` stores a token in $HF_CACHE/token instead.
# GPU access: Jetson registers the "nvidia" docker runtime; desktop/server hosts with the NVIDIA Container
# Toolkit work with `--gpus`. "auto" uses the nvidia runtime when docker has it, else --gpus all if nvidia-smi
# exists on the host, else runs on the CPU (with a warning).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${DISTILLLAB_PROFILE:-cu130}"
IMAGE="${IMAGE:-distilllab:$PROFILE}"
GPUS="${GPUS:-auto}"
DATASET_ROOT="${DATASET_ROOT:-$REPO/data}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE" "$DATASET_ROOT"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "docker/run.sh: image $IMAGE not found on this machine. Build it once with: docker/build.sh $PROFILE" >&2
  echo "  (check the driver with nvidia-smi: >= 580 -> cu130, older -> cu126; then export DISTILLLAB_PROFILE=<profile>)" >&2
  exit 1
fi

GPU_ARGS=()
case "$GPUS" in
  none) ;;
  auto)
    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
      GPU_ARGS=(--runtime nvidia --gpus all)
    elif command -v nvidia-smi >/dev/null 2>&1; then
      GPU_ARGS=(--gpus all)
    else
      echo "docker/run.sh: no NVIDIA runtime or driver found; running on the CPU" >&2
    fi ;;
  *) GPU_ARGS=(--gpus "$GPUS") ;;
esac

CPU_ARGS=()
if [ -n "${CPUSET:-}" ]; then CPU_ARGS=(--cpuset-cpus "$CPUSET"); fi

TTY_ARGS=()
if [ -t 0 ] && [ -t 1 ]; then TTY_ARGS=(-it); fi
if [ $# -eq 0 ]; then set -- bash; fi

exec docker run --rm "${TTY_ARGS[@]}" \
  "${GPU_ARGS[@]}" \
  "${CPU_ARGS[@]}" \
  --ipc host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/hf-cache \
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
  -e HF_TOKEN \
  -e DATASET_ROOT=/data \
  -e DISTILLLAB_IN_DOCKER=1 \
  -e DISTILLLAB_IMAGE="$IMAGE" \
  -e DISTILLLAB_HOST="$(hostname)" \
  -v "$REPO":/workspace \
  -v "$DATASET_ROOT":/data:ro \
  -v "$HF_CACHE":/hf-cache \
  -w /workspace \
  ${DOCKER_EXTRA_ARGS:-} \
  "$IMAGE" "$@"
