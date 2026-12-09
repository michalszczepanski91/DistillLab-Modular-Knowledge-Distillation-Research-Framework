# DistillLab runtime image, one file for every hardware profile (see docker/build.sh and docs/HARDWARE.md).
# Plain Python base + official PyTorch wheels. The wheels bundle the CUDA user-space libraries; the NVIDIA
# container toolkit injects the host driver (libcuda) at run time, so the host needs only a recent enough driver.
# The same torch version is used in every profile; only the CUDA build differs.
# The repository is NOT copied in: it is bind-mounted at run time (docker/run.sh), so the image only pins software.
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

ARG PROFILE=cu130
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
ARG TORCH_VERSION=2.14.1+cu130
ARG TORCHVISION_VERSION=0.29.1+cu130

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf-cache \
    DISTILLLAB_PROFILE=${PROFILE}

RUN apt-get update && apt-get install -y --no-install-recommends git procps && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url ${TORCH_INDEX} torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION}
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
 && python -c "import torch, torchvision, timm, onnx, onnxruntime; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', torch.cuda.get_arch_list(), 'timm', timm.__version__, 'onnx', onnx.__version__, 'ort', onnxruntime.__version__)"

# git refuses to read repositories owned by another uid unless marked safe (provenance records the commit).
RUN git config --system --add safe.directory '*'

WORKDIR /workspace
ENV PYTHONPATH=/workspace
