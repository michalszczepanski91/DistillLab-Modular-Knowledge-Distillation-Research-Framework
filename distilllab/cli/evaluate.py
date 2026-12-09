"""Evaluate a teacher or student defined by a config (optionally with a trained checkpoint).

  # reference accuracy of the (class-restricted) pretrained teacher on the test split
  python scripts/evaluate.py --config configs/experiments/imagenette_depth_sweep_v2/d6_D.yaml --model teacher
  # a trained run's best checkpoint
  python scripts/evaluate.py --run experiments/<name>/<run_id> --checkpoint best --split test
Results are printed as JSON; --out writes them to a new file (existing files are never overwritten).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from distilllab.config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config")
    src.add_argument("--run", help="run directory (uses its config.resolved.yaml)")
    ap.add_argument("--checkpoint", default=None, help="'best', 'last' (with --run) or a path")
    ap.add_argument("--model", choices=["student", "teacher"], default="student")
    ap.add_argument("--split", choices=["val", "test", "both"], default="both")
    ap.add_argument("--precision", default=None)
    ap.add_argument("--complexity", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)

    from distilllab.evaluation.complexity import model_complexity
    from distilllab.evaluation.metrics import evaluate
    from distilllab.runner import build_components, make_loader
    from distilllab.training.checkpoint import load_checkpoint

    cfg_path = Path(a.run) / "config.resolved.yaml" if a.run else Path(a.config)
    cfg = load_config(cfg_path, a.overrides)
    c = build_components(cfg)
    ckpt_path = None
    if a.checkpoint:
        ckpt_path = Path(a.run) / "checkpoints" / f"{a.checkpoint}.pt" if a.run and a.checkpoint in ("best", "last") else Path(a.checkpoint)
        c.student.model.load_state_dict(load_checkpoint(ckpt_path)["model"])
    model = c.teacher if a.model == "teacher" else c.student
    if model is None:
        print("error: no teacher configured", file=sys.stderr)
        return 2
    prec = a.precision or cfg.training.precision
    bs = cfg.training.eval_batch_size or cfg.training.batch_size
    res = {"config": str(cfg_path), "model": a.model, "checkpoint": str(ckpt_path) if ckpt_path else None,
           "precision": prec, "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    for split in (["val", "test"] if a.split == "both" else [a.split]):
        ds = getattr(c.data, split)
        if ds is not None:
            ld = make_loader(ds, bs, cfg.dataset.num_workers, c.device, train=False)
            teacher = c.teacher if (a.model == "student" and c.teacher is not None) else None
            res[split] = evaluate(model, ld, c.device, prec, teacher=teacher)
    if a.complexity:
        net = c.teacher.adapter.model if a.model == "teacher" else c.student.model
        res["complexity"] = model_complexity(net, (cfg.student.in_chans, cfg.student.image_size, cfg.student.image_size))
    if a.model == "teacher" and c.teacher_info:
        res["teacher"] = {k: c.teacher_info[k] for k in ("architecture", "state_dict_sha256", "class_subset_indices")
                          if k in c.teacher_info}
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
