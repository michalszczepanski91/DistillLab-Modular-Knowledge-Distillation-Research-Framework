"""Train / distill a student from a YAML configuration.

  python scripts/train.py --config configs/experiments/smoke_synthetic.yaml [key.path=value ...]
  python scripts/train.py --config <run_dir>/config.resolved.yaml      # reproduce a run
  python scripts/train.py --resume <run_dir>                            # continue an interrupted run
  python scripts/train.py --config X --dry-run                          # validate + build, no training
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import traceback

import yaml

from distilllab.config import ConfigError, config_from_dict, load_config, load_yaml_with_bases, apply_override, to_dict


def _sigterm(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="experiment YAML")
    ap.add_argument("--resume", help="run directory to resume (uses its config.resolved.yaml and last.pt)")
    ap.add_argument("--dry-run", action="store_true", help="validate config, build models, report init; no run dir")
    ap.add_argument("--output-root", help="override output.root")
    ap.add_argument("overrides", nargs="*", help="key.path=value overrides")
    args = ap.parse_args(argv)
    if bool(args.config) == bool(args.resume):
        ap.error("exactly one of --config or --resume is required")

    from distilllab.runner import build_components, run_experiment
    from distilllab.tracking.run import Run

    signal.signal(signal.SIGTERM, _sigterm)
    try:
        if args.resume:
            if args.overrides:
                ap.error("overrides are not allowed with --resume (the stored config is authoritative)")
            run = Run.open(args.resume)
            cfg = load_config(run.path / "config.resolved.yaml")
            if not (run.ckpt_dir / "last.pt").exists():
                print(f"error: {run.ckpt_dir / 'last.pt'} not found; nothing to resume", file=sys.stderr)
                return 2
            resume = True
        else:
            raw = load_yaml_with_bases(args.config)
            original = json.loads(json.dumps(raw))
            overrides = list(args.overrides)
            if args.output_root:
                overrides.append(f"output.root={args.output_root}")
            for o in overrides:
                apply_override(raw, o)
            cfg = config_from_dict(raw)
            if args.dry_run:
                c = build_components(cfg)
                print(yaml.safe_dump(to_dict(cfg), sort_keys=False))
                print("init summary:", json.dumps(c.init_report.summary(), indent=2))
                print("objectives:", json.dumps(c.criterion.describe(), indent=2))
                print("dataset sizes:", c.data.info.get("sizes"))
                return 0
            run = Run.create(cfg, original, overrides)
            resume = False
    except ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2

    print(f"run directory: {run.path}", flush=True)
    try:
        final = run_experiment(cfg, run, resume=resume)
    except KeyboardInterrupt as e:
        run.set_status("interrupted", event="interrupted", reason=str(e) or "KeyboardInterrupt")
        print(f"interrupted; resume with: python scripts/train.py --resume {run.path}", file=sys.stderr)
        return 130
    except BaseException as e:  # noqa: BLE001 - record every failure
        run.log_error(traceback.format_exc())
        run.set_status("failed", event="failed", error=f"{type(e).__name__}: {e}")
        raise
    run.set_status("completed", event="completed")
    ev = final.get("evaluation", {}).get(final.get("reported_checkpoint", "last"), {})
    print(json.dumps({"run": str(run.path), "best_epoch": final.get("best_epoch"), **ev}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
