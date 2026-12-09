#!/usr/bin/env bash
# Build the DistillLab image for a hardware profile.
#
#   docker/build.sh            # default profile: cu130
#   docker/build.sh cu126
#
# Profiles (same torch 2.14.1 / torchvision 0.29.1 / timm / onnx versions; only the CUDA build differs):
#   cu130  CUDA 13.0. Host driver >= 580. Jetson AGX Thor (aarch64, validated), RTX 50xx (Blackwell, needs this
#          profile), and RTX 20/30/40xx, A100, H100 when the driver is >= 580. x86_64 and aarch64 (GH200, DGX Spark).
#   cu126  CUDA 12.6. Host driver >= 525 (CUDA 12 minor-version compatibility; >= 560 recommended).
#          Typical A100 / RTX 20/30/40xx servers with older drivers. Not for Blackwell or Thor.
# Check the host driver with `nvidia-smi`. After building, run: docker/run.sh python scripts/check_env.py
# The image is tagged distilllab:<profile>. docker/run.sh uses distilllab:${DISTILLLAB_PROFILE:-cu130}.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:-${DISTILLLAB_PROFILE:-cu130}}"
TORCH=2.14.1
TORCHVISION=0.29.1
case "$PROFILE" in
  cu130|cu126) ;;
  *) echo "unknown profile '$PROFILE' (use cu130 or cu126)" >&2; exit 2 ;;
esac
exec docker build -f "$REPO/docker/Dockerfile" \
  --build-arg PROFILE="$PROFILE" \
  --build-arg TORCH_INDEX="https://download.pytorch.org/whl/$PROFILE" \
  --build-arg TORCH_VERSION="$TORCH+$PROFILE" \
  --build-arg TORCHVISION_VERSION="$TORCHVISION+$PROFILE" \
  -t "distilllab:$PROFILE" "$REPO"
