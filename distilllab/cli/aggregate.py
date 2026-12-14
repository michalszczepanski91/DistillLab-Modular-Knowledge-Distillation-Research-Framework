"""Aggregate experiment runs into comparable tables (and an optional figure).

  python scripts/aggregate.py --root experiments --filter imagenette --out experiments/_aggregates/<name>

Writes runs.csv (one row per run, every status, so failed/interrupted runs stay visible),
summary.csv / summary.md (completed runs grouped by condition: mean, sample std, n over seeds)
and optionally test_top1_vs_depth.png. Never overwrites an existing output directory.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml


def _load(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def objectives_label(objs: list[dict]) -> str:
    parts = []
    for o in objs:
        prm = ",".join(f"{k}={v}" for k, v in sorted((o.get("params") or {}).items()) if k != "scale_by_t2")
        parts.append(f"{o['type']}:{o['weight']:g}" + (f"({prm})" if prm else ""))
    return " + ".join(parts)


def collect(root: Path, name_filter: str | None) -> list[dict]:
    rows = []
    for status_file in sorted(root.glob("*/*/status.json")):
        run = status_file.parent
        if run.parent.name.startswith("_") or (name_filter and name_filter not in run.parent.name):
            continue
        st = _load(status_file) or {}
        cfg = yaml.safe_load((run / "config.resolved.yaml").read_text()) if (run / "config.resolved.yaml").exists() else {}
        fin = _load(run / "final_metrics.json") or {}
        prov = _load(run / "provenance.json") or {}
        tev = _load(run / "teacher_eval.json") or {}
        rep = fin.get("reported_checkpoint", "last")
        ev = (fin.get("evaluation") or {}).get(rep, {})
        st_c = fin.get("student_complexity") or {}
        s = cfg.get("student", {})
        gpu = ((prov.get("hardware") or {}).get("gpu") or {}).get("name")
        rows.append({
            "experiment": run.parent.name, "run_id": run.name, "status": st.get("status"),
            "seed": cfg.get("experiment", {}).get("seed"), "dataset": cfg.get("dataset", {}).get("name"),
            "depth": s.get("depth"), "embed_dim": s.get("embed_dim"),
            "init": (s.get("initialization") or {}).get("strategy"),
            "init_source": ((s.get("initialization") or {}).get("source") or {}).get("architecture"),
            "teacher": (cfg.get("teacher") or {}).get("architecture"),
            "objectives": objectives_label(cfg.get("distillation", {}).get("objectives", [])),
            "epochs": cfg.get("training", {}).get("epochs"),
            "precision": cfg.get("training", {}).get("precision"),
            "lr": (cfg.get("training", {}).get("optimizer") or {}).get("learning_rate"),
            "hardware": gpu or (prov.get("hardware") or {}).get("machine") or "unknown",
            "best_epoch": fin.get("best_epoch"),
            "reported_checkpoint": rep,
            "val_top1": (ev.get("val") or {}).get("top1"), "test_top1": (ev.get("test") or {}).get("top1"),
            "test_top5": (ev.get("test") or {}).get("top5"), "test_loss": (ev.get("test") or {}).get("loss"),
            "test_teacher_agreement": (ev.get("test") or {}).get("teacher_agreement"),
            "teacher_test_top1": (tev.get("test") or {}).get("top1"),
            "params_M": st_c.get("parameters", 0) / 1e6 if st_c else None, "gmacs": st_c.get("gmacs"),
            "source_sha256": (prov.get("source_sha256") or "")[:12], "git_commit": ((prov.get("git") or {}).get("commit") or "")[:12],
        })
    return rows


# Only seeds are averaged. Runs that differ in anything else, including the learning rate, hardware or precision,
# are never averaged together.
GROUP = ("dataset", "depth", "embed_dim", "init", "init_source", "teacher", "objectives", "lr", "epochs",
         "precision", "hardware")
METRICS = ("val_top1", "test_top1", "test_top5", "test_loss", "test_teacher_agreement", "params_M", "gmacs")


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["status"] == "completed":
            groups.setdefault(tuple(r[k] for k in GROUP), []).append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        row = dict(zip(GROUP, key))
        row["n"] = len(rs)
        row["seeds"] = " ".join(str(r["seed"]) for r in rs)
        for m in METRICS:
            vals = [r[m] for r in rs if r[m] is not None]
            row[f"{m}_mean"] = statistics.fmean(vals) if vals else None
            row[f"{m}_std"] = statistics.stdev(vals) if len(vals) > 1 else None
        out.append(row)
    return out


def _init(s):
    return s["init"] + (f" from {s['init_source']}" if s.get("init_source") else "")


def _lr(v):
    return "-" if v is None else f"{v:g}"


def _fmt(mean, std, nd=2):
    if mean is None:
        return "-"
    return f"{mean:.{nd}f}" + (f" ± {std:.{nd}f}" if std is not None else "")


def write_outputs(rows, summary, out: Path, plot: bool) -> None:
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("runs.csv", rows), ("summary.csv", summary)):
        if data:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    lines = [f"# Aggregate ({dt.datetime.now().isoformat(timespec='seconds')})", "",
             "Mean ± sample std over seeds (std omitted when n = 1). Reported checkpoint per run: see runs.csv.", "",
             "| hardware | precision | dataset | depth | init | teacher | objectives | lr | epochs | n | val top1 | test top1 | test top5 | teacher agr. | params (M) | GMACs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['hardware']} | {s['precision']} | {s['dataset']} | {s['depth']} | {_init(s)} | {s['teacher'] or '-'} | {s['objectives']} | {_lr(s['lr'])} | {s['epochs']} | {s['n']} | "
                     f"{_fmt(s['val_top1_mean'], s['val_top1_std'])} | {_fmt(s['test_top1_mean'], s['test_top1_std'])} | "
                     f"{_fmt(s['test_top5_mean'], s['test_top5_std'])} | "
                     f"{_fmt(s['test_teacher_agreement_mean'], s['test_teacher_agreement_std'])} | "
                     f"{_fmt(s['params_M_mean'], None)} | {_fmt(s['gmacs_mean'], None, 3)} |")
    other = [r for r in rows if r["status"] != "completed"]
    if other:
        lines += ["", "Runs not completed (excluded from the summary):", ""]
        lines += [f"- {r['experiment']}/{r['run_id']}: {r['status']}" for r in other]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    if plot and summary:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        conds: dict[str, list] = {}
        for s in summary:
            hw = f" [{s['hardware']}]" if len({x["hardware"] for x in summary}) > 1 else ""
            lrs = f" lr {_lr(s['lr'])}" if len({x["lr"] for x in summary}) > 1 else ""
            conds.setdefault(f"{s['init']} | {s['objectives']}{lrs}{hw}", []).append(s)
        for label, ss in conds.items():
            ss = sorted(ss, key=lambda s: s["depth"])
            ax.errorbar([s["depth"] for s in ss], [s["test_top1_mean"] for s in ss],
                        yerr=[s["test_top1_std"] or 0 for s in ss], marker="o", capsize=3, label=label)
        ax.set_xlabel("student depth (encoder blocks)")
        ax.set_ylabel("test top-1 (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "test_top1_vs_depth.png", dpi=150)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="experiments")
    ap.add_argument("--filter", help="substring of experiment names to include")
    ap.add_argument("--out", help="output directory (must not exist)")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args(argv)
    rows = collect(Path(a.root), a.filter)
    if not rows:
        print("no runs found", file=sys.stderr)
        return 1
    summary = summarize(rows)
    out = Path(a.out) if a.out else Path(a.root) / "_aggregates" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if out.exists():
        print(f"error: {out} exists; refusing to overwrite", file=sys.stderr)
        return 2
    write_outputs(rows, summary, out, a.plot)
    print((out / "summary.md").read_text())
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
