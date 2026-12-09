"""Machine-readable metric logging: CSV + JSONL (+ optional TensorBoard)."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Optional


class _CSV:
    def __init__(self, path: Path):
        self.path = path
        self.fields: Optional[list[str]] = None
        if path.exists():
            with open(path) as f:
                header = f.readline().strip()
                self.fields = header.split(",") if header else None

    def write(self, row: dict[str, Any]) -> None:
        new = self.fields is None
        if new:
            self.fields = list(row)
        extra = [k for k in row if k not in self.fields]
        if extra:  # new column (e.g. validation metrics on a later epoch): rewrite with wider header
            with open(self.path, newline="") as f:
                old_rows = list(csv.DictReader(f))
            self.fields = self.fields + extra
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.fields)
                w.writeheader()
                w.writerows(old_rows)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields)
            if new:
                w.writeheader()
            w.writerow(row)


class MetricsLogger:
    def __init__(self, metrics_dir: Path, tensorboard_dir: Optional[Path] = None):
        metrics_dir.mkdir(parents=True, exist_ok=True)
        self.dir = metrics_dir
        self._csv: dict[str, _CSV] = {}
        self.tb = None
        if tensorboard_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb = SummaryWriter(str(tensorboard_dir))
            except Exception:  # tensorboard optional
                self.tb = None

    def log(self, stream: str, row: dict[str, Any], step: Optional[int] = None) -> None:
        if stream not in self._csv:
            self._csv[stream] = _CSV(self.dir / f"{stream}.csv")
        self._csv[stream].write(row)
        with open(self.dir / f"{stream}.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if self.tb is not None and step is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and k not in ("epoch", "step"):
                    self.tb.add_scalar(f"{stream}/{k}", v, step)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()
