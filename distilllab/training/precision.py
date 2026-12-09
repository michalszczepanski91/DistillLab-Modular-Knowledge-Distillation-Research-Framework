"""Mixed-precision helpers."""
from __future__ import annotations

import contextlib

import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    if precision not in DTYPES:
        raise ValueError(f"unknown precision {precision!r}")
    return torch.autocast(device_type=device.type, dtype=DTYPES[precision])


def make_grad_scaler(device: torch.device, precision: str) -> torch.amp.GradScaler:
    # Loss scaling is needed only for fp16; for bf16/fp32 the scaler is disabled (no-op).
    return torch.amp.GradScaler(device.type, enabled=(precision == "fp16"))


def arch_supported(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Whether a PyTorch build compiled for ``arch_list`` can run on a GPU of compute ``capability``.

    CUDA rules: a cubin ``sm_XY`` runs on any GPU of the same major version X with minor >= Y
    (e.g. sm_80 code runs on an RTX 3090, sm_86). PTX ``compute_XY`` can be JIT-compiled for any GPU >= X.Y.
    Exception (as reported by PyTorch itself): Jetson Orin, sm_87, needs sm_87 code; sm_80 cubins do not run on it.
    """
    major, minor = capability
    for a in arch_list:
        kind, _, num = a.partition("_")
        if not num.isdigit():
            continue
        amaj, amin = int(num[:-1]), int(num[-1])
        if kind == "sm" and amaj == major and amin <= minor and (capability != (8, 7) or amin == 7):
            return True
        if kind == "compute" and (amaj, amin) <= (major, minor):
            return True
    return False


def check_device_support(device: torch.device, precision: str) -> None:
    """Fail early, with a clear message, if this GPU cannot run the build or the requested precision.

    The precision is never silently changed: a run on a GPU without native bf16 must be configured with
    ``training.precision=fp16`` (or fp32) explicitly, and the resolved config records that choice.
    """
    if device.type != "cuda":
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = torch.cuda.get_device_capability(idx)
    name = torch.cuda.get_device_name(idx)
    archs = torch.cuda.get_arch_list()
    if archs and not arch_supported(cap, archs):
        raise RuntimeError(
            f"GPU {name} (sm_{cap[0]}{cap[1]}) is not supported by this PyTorch build "
            f"(CUDA {torch.version.cuda}, archs {archs}). Use another docker profile (docker/build.sh).")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(
            f"GPU {name} (sm_{cap[0]}{cap[1]}) has no native bf16 support. "
            "Override the precision explicitly, e.g. training.precision=fp16 evaluation.benchmark.precision=fp16.")


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = torch.device(spec)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"training.device={spec} requested but CUDA is not available")
    return d
