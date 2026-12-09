"""Inference benchmark of the student (or teacher) architecture defined by a config.

  python scripts/benchmark.py --config configs/models/student_d6.yaml --batch-sizes 1 64 --precision bf16
Weights do not affect latency, so the model is built randomly initialized (no dataset needed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="any YAML with a `student:` (and optionally `teacher:`) section")
    ap.add_argument("--model", choices=["student", "teacher"], default="student")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--precision", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    from distilllab.config import _from_dict, StudentConfig, TeacherConfig, apply_override, load_yaml_with_bases, _interpolate_env
    from distilllab.evaluation.benchmark import benchmark_inference
    from distilllab.evaluation.complexity import model_complexity
    from distilllab.models import build_student, load_teacher
    from distilllab.training.precision import resolve_device

    raw = load_yaml_with_bases(a.config)
    for o in a.overrides:
        apply_override(raw, o)
    raw = _interpolate_env(raw)
    s_cfg = _from_dict(StudentConfig, raw.get("student", {}), "student")
    if a.model == "teacher":
        t_cfg = _from_dict(TeacherConfig, raw["teacher"], "teacher")
        t_cfg.pretrained = False
        net = load_teacher(t_cfg)
    else:
        net = build_student(s_cfg)
    dev = resolve_device(a.device)
    net = net.to(dev).eval()
    shape = (s_cfg.in_chans, s_cfg.image_size, s_cfg.image_size)
    res = {"config": a.config, "model": a.model, "complexity": model_complexity(net, shape),
           **benchmark_inference(net, shape, a.batch_sizes, dev, a.precision, a.warmup, a.iters)}
    res["complexity"].pop("macs_by_op", None)
    print(json.dumps(res, indent=2))
    if a.out:
        out = Path(a.out)
        if out.exists():
            print(f"error: {out} exists; refusing to overwrite", file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
