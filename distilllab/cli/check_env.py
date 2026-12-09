"""Check that this machine and docker profile can run DistillLab, and which precision to use.

  docker/run.sh python scripts/check_env.py

Prints a JSON report: software versions, the GPU and whether this PyTorch build supports it, native bf16,
and a short numerical self-test on the device (matmul, attention and a ViT forward pass in fp32 and in the
recommended precision, compared against the CPU). Exit code 0 means ready, 1 means a problem (reason printed).
"""
from __future__ import annotations

import json
import os
import platform
import sys


def main(argv=None) -> int:
    import torch

    from distilllab.training.precision import arch_supported

    rep: dict = {"python": platform.python_version(), "machine": platform.machine(), "torch": torch.__version__,
                 "torch_cuda": torch.version.cuda, "docker_profile": os.environ.get("DISTILLLAB_PROFILE"),
                 "cuda_available": torch.cuda.is_available()}
    problems: list[str] = []
    for m in ("timm", "onnx", "onnxruntime"):
        try:
            rep[m] = __import__(m).__version__
        except Exception as e:
            problems.append(f"{m} not importable: {e}")
    if not torch.cuda.is_available():
        rep["recommended_precision"] = "fp32"
        rep["note"] = "no CUDA device visible: CPU only (tests and smoke runs work; training is slow)"
    else:
        archs = torch.cuda.get_arch_list()
        rep["torch_arch_list"] = archs
        gpus = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            cap = (p.major, p.minor)
            ok = arch_supported(cap, archs)
            gpus.append({"index": i, "name": p.name, "capability": f"{p.major}.{p.minor}",
                         "memory_gb": round(p.total_memory / 2**30, 1), "multiprocessors": p.multi_processor_count,
                         "arch_supported_by_build": ok})
            if not ok:
                problems.append(f"GPU {i} {p.name} (sm_{p.major}{p.minor}) is not in this build's arch list {archs}: "
                                "use another docker profile (docker/build.sh)")
        rep["gpus"] = gpus
        if not problems:
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            rep["native_bf16"] = bf16
            rep["recommended_precision"] = "bf16" if bf16 else "fp16"
            if not bf16:
                rep["note"] = ("no native bf16 (pre-Ampere GPU): run with training.precision=fp16 "
                               "evaluation.benchmark.precision=fp16; results are then not comparable with bf16 runs")
            try:
                rep["self_test"] = _self_test(rep["recommended_precision"])
            except Exception as e:  # e.g. driver too old for this CUDA build
                problems.append(f"GPU self-test failed: {type(e).__name__}: {e}")
            else:
                if not rep["self_test"]["passed"]:
                    problems.append("GPU self-test: results differ from the CPU more than expected")
    rep["ready"] = not problems
    rep["problems"] = problems
    print(json.dumps(rep, indent=2))
    return 0 if not problems else 1


def _self_test(precision: str) -> dict:
    import timm
    import torch
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(0)
    dev = torch.device("cuda")
    a, b = torch.randn(256, 512, generator=g), torch.randn(512, 128, generator=g)
    q, k, v = (torch.randn(2, 6, 197, 64, generator=g) for _ in range(3))
    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=10, depth=2).eval()
    x = torch.randn(4, 3, 224, 224, generator=g)
    with torch.no_grad():
        ref = {"matmul": a @ b, "attention": F.scaled_dot_product_attention(q, k, v), "vit": model(x)}
        out32 = {"matmul": a.to(dev) @ b.to(dev),
                 "attention": F.scaled_dot_product_attention(q.to(dev), k.to(dev), v.to(dev)),
                 "vit": model.to(dev)(x.to(dev))}
        dt = torch.bfloat16 if precision == "bf16" else torch.float16
        with torch.autocast("cuda", dtype=dt):
            vit_amp = model(x.to(dev)).float()
    torch.cuda.synchronize()
    rel = lambda o, r: float((o.float().cpu() - r).norm() / r.norm())
    res = {f"{k}_fp32_rel_err": rel(out32[k], ref[k]) for k in ref}
    res[f"vit_{precision}_rel_err"] = rel(vit_amp, ref["vit"])
    # fp32 on GPU may use TF32 for matmuls (~1e-3); reduced precision ~1e-2.
    res["passed"] = all(v < 5e-3 for k, v in res.items() if "fp32" in k) and res[f"vit_{precision}_rel_err"] < 5e-2
    return res


if __name__ == "__main__":
    sys.exit(main())
