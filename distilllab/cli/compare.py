"""Compare training conditions across seeds (campaign analysis).

  # stage 1: learning-rate choice per condition (pre-registered rule, EXPERIMENT_PROTOCOL.md §8)
  python scripts/compare.py select-lr --filter imagenette_lrsweep_
  # stage 2: paired differences between conditions per depth
  python scripts/compare.py paired --filter imagenette_v2_ [--out experiments/_aggregates/<name>]

Conditions and depths are parsed from experiment names `<prefix>_d<depth>_<A|B|C|D>_...`; the learning rate
is read from each run's config.resolved.yaml.
Only completed runs count; runs on different hardware or precision are never mixed (an error is raised).
Uses val for selection and test only for reporting.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import sys
from pathlib import Path

from distilllab.cli.aggregate import collect

NAME_RE = re.compile(r"_d(?P<depth>\d+)_(?P<cond>[A-Z])_")
PAIRS = (("B", "A", "teacher weights"), ("C", "A", "logit KD from scratch"),
         ("D", "B", "logit KD on top of teacher weights"), ("D", "A", "both"))


def parse(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["status"] != "completed":
            continue
        m = NAME_RE.search(r["experiment"])
        if not m:
            continue
        if r.get("lr") is None:
            raise SystemExit(f"{r['experiment']}/{r['run_id']}: no training.optimizer.learning_rate in its config")
        r = dict(r, cond=m["cond"], depth=int(m["depth"]), lr=float(r["lr"]))
        out.append(r)
    hw = {(r["hardware"], r["precision"]) for r in out}
    if len(hw) > 1:
        raise SystemExit(f"runs from different hardware/precision {sorted(hw)}: filter them apart")
    return out


def select_lr(rows: list[dict], reference_lr: float = 2.5e-4, tie: float = 0.1, edge_margin: float = 0.5) -> dict:
    """For each condition: the LR with the highest mean best-val top-1 over depths (one run per depth and LR)."""
    res = {}
    for cond in sorted({r["cond"] for r in rows}):
        rs = [r for r in rows if r["cond"] == cond]
        depths = sorted({r["depth"] for r in rs})
        table = {}
        for lr in sorted({r["lr"] for r in rs}):
            vals = {r["depth"]: r["val_top1"] for r in rs if r["lr"] == lr}
            if sorted(vals) != depths:
                raise SystemExit(f"condition {cond}, lr {lr:g}: runs missing for depths {set(depths) - set(vals)}")
            table[lr] = {"per_depth_val": vals, "mean_val": statistics.fmean(vals.values()),
                         "per_depth_test_not_used": {r["depth"]: r["test_top1"] for r in rs if r["lr"] == lr}}
        best = max(m["mean_val"] for m in table.values())
        tied = [lr for lr, m in table.items() if best - m["mean_val"] <= tie]
        chosen = min(tied, key=lambda lr: abs(math.log(lr / reference_lr)))
        lrs = sorted(table)
        i = lrs.index(chosen)
        at_edge = i in (0, len(lrs) - 1) and len(lrs) > 1
        neighbour = lrs[1] if i == 0 else lrs[-2]
        extend = at_edge and table[chosen]["mean_val"] - table[neighbour]["mean_val"] > edge_margin
        res[cond] = {"chosen_lr": chosen, "at_grid_edge": at_edge, "extend_grid": extend,
                     "direction": ("lower" if i == 0 else "higher") if extend else None, "grid": table}
    return res


def paired(rows: list[dict]) -> list[dict]:
    """Per depth and condition pair: differences of test top-1 over seeds present in both conditions."""
    out = []
    by = {(r["depth"], r["cond"], r["seed"]): r for r in rows}
    for depth in sorted({r["depth"] for r in rows}, reverse=True):
        for hi, lo, what in PAIRS:
            seeds = sorted(s for (d, c, s) in by if d == depth and c == hi and (depth, lo, s) in by)
            if not seeds:
                continue
            diffs = [by[(depth, hi, s)]["test_top1"] - by[(depth, lo, s)]["test_top1"] for s in seeds]
            n = len(diffs)
            mean = statistics.fmean(diffs)
            sd = statistics.stdev(diffs) if n > 1 else None
            se = sd / math.sqrt(n) if sd is not None else None
            out.append({"depth": depth, "pair": f"{hi}-{lo}", "effect": what, "n": n, "seeds": seeds,
                        "mean_diff": mean, "std": sd, "se": se, "diffs": diffs,
                        "supported": (abs(mean) > 2 * se) if se else None})
    return out


def summary(rows: list[dict]) -> list[dict]:
    out = []
    for depth in sorted({r["depth"] for r in rows}, reverse=True):
        for cond in sorted({r["cond"] for r in rows}):
            rs = [r for r in rows if r["depth"] == depth and r["cond"] == cond]
            if rs:
                t = [r["test_top1"] for r in rs]
                out.append({"depth": depth, "cond": cond, "lr": rs[0]["lr"], "n": len(rs),
                            "seeds": sorted(r["seed"] for r in rs), "test_mean": statistics.fmean(t),
                            "test_std": statistics.stdev(t) if len(t) > 1 else None,
                            "test_min": min(t), "test_max": max(t),
                            "agreement_mean": statistics.fmean(r["test_teacher_agreement"] for r in rs),
                            "runs": [f"{r['experiment']}/{r['run_id']}" for r in rs]})
    return out


def _f(v, nd=2):
    return "-" if v is None else f"{v:+.{nd}f}" if isinstance(v, float) and v < 0 else f"{v:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select-lr", "paired"])
    ap.add_argument("--root", default="experiments")
    ap.add_argument("--filter", required=True)
    ap.add_argument("--out", help="directory for the JSON/Markdown result (must not exist)")
    a = ap.parse_args(argv)
    rows = parse(collect(Path(a.root), a.filter))
    if not rows:
        print("no completed runs found", file=sys.stderr)
        return 1
    lines = [f"# {a.mode} ({dt.datetime.now().isoformat(timespec='seconds')}), filter `{a.filter}`, "
             f"{len(rows)} completed runs, hardware {rows[0]['hardware']}, precision {rows[0]['precision']}", ""]
    if a.mode == "select-lr":
        res = select_lr(rows)
        lines += ["| condition | lr | " + " | ".join(f"val d{d}" for d in sorted({r['depth'] for r in rows})) +
                  " | mean val | chosen |", "|---" * (4 + len({r['depth'] for r in rows})) + "|"]
        for cond, c in res.items():
            for lr, m in c["grid"].items():
                lines.append(f"| {cond} | {lr:g} | " + " | ".join(f"{v:.2f}" for _, v in sorted(m["per_depth_val"].items()))
                             + f" | {m['mean_val']:.2f} | {'**yes**' if lr == c['chosen_lr'] else ''} |")
            if c["extend_grid"]:
                lines.append(f"| {cond} | extend the grid {c['direction']} (chosen LR at the edge, margin > 0.5 pp) | | | | |")
    else:
        res = {"summary": summary(rows), "paired": paired(rows)}
        lines += ["| depth | cond | lr | n | test top-1 mean ± std | min–max | agreement |", "|---|---|---|---|---|---|---|"]
        for s in res["summary"]:
            sd = f" ± {s['test_std']:.2f}" if s["test_std"] is not None else ""
            lines.append(f"| {s['depth']} | {s['cond']} | {s['lr']:g} | {s['n']} | {s['test_mean']:.2f}{sd} | "
                         f"{s['test_min']:.2f}–{s['test_max']:.2f} | {s['agreement_mean']:.2f} |")
        lines += ["", "| depth | difference | effect | n | mean (pp) | std | 2×SE | supported |",
                  "|---|---|---|---|---|---|---|---|"]
        for p in res["paired"]:
            lines.append(f"| {p['depth']} | {p['pair']} | {p['effect']} | {p['n']} | {p['mean_diff']:+.2f} | "
                         f"{_f(p['std'])} | {_f(2 * p['se'] if p['se'] else None)} | "
                         f"{'-' if p['supported'] is None else 'yes' if p['supported'] else 'no'} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        (out / f"{a.mode}.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
        (out / f"{a.mode}.md").write_text(text)
        print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
