"""Campaign analysis (distilllab/cli/compare.py): the pre-registered LR rule and paired differences."""
import json

import pytest

from distilllab.cli.compare import main, paired, parse, select_lr


def _rows(cond, vals_by_lr):
    """vals_by_lr: {lr: {depth: val_top1}} -> rows as parse() returns them."""
    return [{"cond": cond, "depth": d, "lr": lr, "val_top1": v, "test_top1": v - 1.0}
            for lr, per_depth in vals_by_lr.items() for d, v in per_depth.items()]


def test_select_lr_picks_best_mean_val():
    res = select_lr(_rows("A", {1.25e-4: {6: 70, 4: 70}, 2.5e-4: {6: 72, 4: 71}, 5e-4: {6: 71, 4: 70.5}}))["A"]
    assert res["chosen_lr"] == 2.5e-4 and not res["at_grid_edge"] and not res["extend_grid"]


def test_select_lr_tie_goes_to_reference():
    # 7.5e-5 wins by 0.05 pp (< 0.1 tie margin) -> 2.5e-4 is chosen because it is the reference LR
    res = select_lr(_rows("B", {2.5e-5: {6: 90, 4: 88}, 7.5e-5: {6: 95.05, 4: 93}, 2.5e-4: {6: 95, 4: 93}}))["B"]
    assert res["chosen_lr"] == 2.5e-4


def test_select_lr_edge_extension():
    grid = {2.5e-5: {6: 97, 4: 95}, 7.5e-5: {6: 96, 4: 94}, 2.5e-4: {6: 94, 4: 92}}
    res = select_lr(_rows("D", grid))["D"]
    assert res["chosen_lr"] == 2.5e-5 and res["at_grid_edge"] and res["extend_grid"] and res["direction"] == "lower"
    # edge but margin <= 0.5 pp -> no extension
    grid[7.5e-5] = {6: 96.8, 4: 94.8}
    res = select_lr(_rows("D", grid))["D"]
    assert res["at_grid_edge"] and not res["extend_grid"] and res["direction"] is None


def test_select_lr_requires_every_depth():
    with pytest.raises(SystemExit):
        select_lr(_rows("A", {1e-4: {6: 70, 4: 70}}) + _rows("A", {2e-4: {6: 71}}))


def test_paired_differences_and_support():
    rows = []
    for seed, (a, b) in enumerate([(70.0, 90.0), (71.0, 91.0), (69.0, 90.5)]):
        rows += [{"depth": 6, "cond": "A", "seed": seed, "test_top1": a},
                 {"depth": 6, "cond": "B", "seed": seed, "test_top1": b}]
    rows.append({"depth": 6, "cond": "C", "seed": 0, "test_top1": 70.2})  # n = 1: no SE, no verdict
    out = {p["pair"]: p for p in paired(rows)}
    assert out["B-A"]["n"] == 3 and out["B-A"]["diffs"] == [20.0, 20.0, 21.5]
    assert out["B-A"]["mean_diff"] == pytest.approx(20.5) and out["B-A"]["supported"] is True
    assert out["C-A"]["n"] == 1 and out["C-A"]["se"] is None and out["C-A"]["supported"] is None
    assert "D-B" not in out


def test_parse_rejects_mixed_hardware():
    base = {"status": "completed", "experiment": "x_d6_A_random", "run_id": "r", "lr": 1e-4, "precision": "bf16"}
    with pytest.raises(SystemExit):
        parse([dict(base, hardware="NVIDIA Thor"), dict(base, hardware="NVIDIA A100")])
    rows = parse([dict(base, hardware="NVIDIA Thor"), dict(base, status="failed", hardware="NVIDIA A100")])
    assert len(rows) == 1 and rows[0]["cond"] == "A" and rows[0]["depth"] == 6


def _fake_run(root, exp, run, seed, lr, val, test):
    d = root / exp / run
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"status": "completed"}))
    (d / "config.resolved.yaml").write_text(
        f"experiment: {{seed: {seed}}}\ndataset: {{name: d}}\nstudent: {{depth: 6, embed_dim: 384}}\n"
        f"training: {{epochs: 1, precision: bf16, optimizer: {{learning_rate: {lr}}}}}\ndistillation: {{objectives: []}}\n")
    (d / "provenance.json").write_text(json.dumps({"hardware": {"gpu": {"name": "NVIDIA Thor"}}}))
    (d / "final_metrics.json").write_text(json.dumps({"reported_checkpoint": "best", "evaluation": {"best": {
        "val": {"top1": val}, "test": {"top1": test, "teacher_agreement": test}}}}))


def test_cli_paired_reads_lr_from_config(tmp_path):
    # stage-2 names carry no _lr suffix: the LR must come from config.resolved.yaml
    for s in (1, 2):
        _fake_run(tmp_path, "v2_d6_A_random_supervised", f"a{s}", s, 2.5e-4, 70.0, 70.0 + s)
        _fake_run(tmp_path, "v2_d6_B_teacherinit_supervised", f"b{s}", s, 7.5e-5, 90.0, 90.0 + 2 * s)
    out = tmp_path / "out"
    assert main(["paired", "--root", str(tmp_path), "--filter", "v2_", "--out", str(out)]) == 0
    res = json.loads((out / "paired.json").read_text())
    assert {s["cond"]: s["lr"] for s in res["summary"]} == {"A": 2.5e-4, "B": 7.5e-5}
    assert res["paired"][0]["pair"] == "B-A" and res["paired"][0]["diffs"] == [21.0, 22.0]
    with pytest.raises(FileExistsError):  # never overwrite an analysis
        main(["paired", "--root", str(tmp_path), "--filter", "v2_", "--out", str(out)])
