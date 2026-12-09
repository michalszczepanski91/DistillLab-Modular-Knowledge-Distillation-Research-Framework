"""Self-contained, never-overwritten experiment run directories.

Layout of experiments/<experiment.name>/<run_id>/ :
  config.original.yaml   merged input config (before validation/defaults) + CLI overrides
  config.resolved.yaml   fully resolved config (re-run with: train.py --config <this file>)
  provenance.json        git commit/dirty, environment, hardware, command line
  git_diff.patch         uncommitted changes at launch (if any)
  code_snapshot.tar.gz   framework source at launch (provenance independent of git); hash in provenance.json
  pip_freeze.txt         installed packages
  status.json            running | completed | failed | interrupted (+ history of events)
  error.log              traceback of a failure
  dataset.json, teacher.json, student.json, init_report.json, objectives.json
  metrics/               train_steps.csv/jsonl, epochs.csv/jsonl
  checkpoints/           last.pt (full state), best.pt (model + metadata)
  final_metrics.json     final evaluation (best checkpoint on test split), complexity, benchmark
  tensorboard/
"""
from __future__ import annotations

import datetime as dt
import json
import secrets
import sys
from pathlib import Path
from typing import Any

import yaml

from distilllab.config import Config, save_config
from distilllab.tracking import provenance


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    return repr(o)


class Run:
    def __init__(self, path: Path):
        self.path = path
        self.metrics_dir = path / "metrics"
        self.ckpt_dir = path / "checkpoints"

    @property
    def run_id(self) -> str:
        return self.path.name

    @classmethod
    def create(cls, cfg: Config, original: dict, overrides: list[str], root: str | Path | None = None) -> "Run":
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}_s{cfg.experiment.seed}_{secrets.token_hex(3)}"
        base = Path(root or cfg.output.root) / cfg.experiment.name
        path = base / run_id
        path.mkdir(parents=True, exist_ok=False)  # never reuse/overwrite a run directory
        run = cls(path)
        run.metrics_dir.mkdir()
        run.ckpt_dir.mkdir()
        (path / "config.original.yaml").write_text(
            yaml.safe_dump({"config": original, "cli_overrides": overrides}, sort_keys=False)
        )
        if cfg.output.save_resolved_config:
            save_config(cfg, path / "config.resolved.yaml")
        git = provenance.git_info()
        source_sha256 = provenance.code_snapshot(path / "code_snapshot.tar.gz")
        run.write_json("provenance.json", {
            "source_sha256": source_sha256,
            "run_id": run_id,
            "created": _now(),
            "command": sys.argv,
            "git": git,
            "environment": provenance.environment_info(),
            "hardware": provenance.hardware_info(),
            "seed": cfg.experiment.seed,
        })
        if git.get("dirty"):
            (path / "git_diff.patch").write_text(provenance.git_diff())
        (path / "pip_freeze.txt").write_text(provenance.pip_freeze())
        run.set_status("running", event="created")
        return run

    @classmethod
    def open(cls, path: str | Path) -> "Run":
        path = Path(path)
        if not (path / "status.json").is_file():
            raise FileNotFoundError(f"{path} is not a DistillLab run directory")
        return cls(path)

    def write_json(self, name: str, obj: Any) -> None:
        p = self.path / name
        p.write_text(json.dumps(obj, indent=2, default=_json_default))

    def read_json(self, name: str) -> Any:
        return json.loads((self.path / name).read_text())

    def set_status(self, status: str, event: str | None = None, **info: Any) -> None:
        p = self.path / "status.json"
        st = json.loads(p.read_text()) if p.exists() else {"history": []}
        st["status"] = status
        st["updated"] = _now()
        st.update(info)
        st["history"].append({"time": _now(), "status": status, "event": event or status, **info})
        p.write_text(json.dumps(st, indent=2, default=_json_default))

    def log_error(self, text: str) -> None:
        with open(self.path / "error.log", "a") as f:
            f.write(f"[{_now()}]\n{text}\n")
