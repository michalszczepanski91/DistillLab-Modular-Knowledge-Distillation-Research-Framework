"""Hardware portability: GPU arch compatibility rule, explicit failure on unsupported precision,
and aggregation that never averages runs from different hardware."""
import json

import pytest
import torch

from distilllab.training import precision as P


@pytest.mark.parametrize("cap,archs,ok", [
    ((8, 0), ["sm_80", "sm_90"], True),            # A100
    ((8, 6), ["sm_80", "sm_90"], True),            # RTX 3090 runs sm_80 cubins
    ((8, 9), ["sm_80", "sm_90", "sm_120"], True),  # RTX 4090
    ((7, 5), ["sm_80", "sm_90"], False),           # RTX 2080 needs sm_75
    ((7, 5), ["sm_75", "sm_80"], True),
    ((12, 0), ["sm_80", "sm_90"], False),          # RTX 5090 not in a CUDA 12.6 build
    ((12, 0), ["sm_80", "compute_90"], True),      # PTX can be JIT-compiled forward
    ((11, 0), ["sm_80", "sm_90", "sm_100", "sm_110"], True),  # Thor
    ((9, 0), ["sm_100"], False),                   # newer minor/major cubins do not run on older GPUs
    ((8, 7), ["sm_80", "sm_90"], False),           # Jetson Orin needs sm_87 code
    ((8, 7), ["sm_80", "sm_87"], True),
])
def test_arch_supported(cap, archs, ok):
    assert P.arch_supported(cap, archs) is ok


def test_bf16_on_gpu_without_native_bf16_fails_explicitly(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=None: "GeForce RTX 2080")
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80"])
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    dev = torch.device("cuda", 0)
    with pytest.raises(RuntimeError, match="training.precision=fp16"):
        P.check_device_support(dev, "bf16")
    P.check_device_support(dev, "fp16")  # explicit fp16 is accepted
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_90"])
    with pytest.raises(RuntimeError, match="docker profile"):
        P.check_device_support(dev, "fp16")


def test_cpu_device_needs_no_checks():
    P.check_device_support(torch.device("cpu"), "bf16")


def test_aggregate_separates_hardware(tmp_path):
    from distilllab.cli.aggregate import collect, summarize

    for i, gpu in enumerate(["NVIDIA A100-SXM4-80GB", "NVIDIA Thor", "NVIDIA Thor"]):
        d = tmp_path / "exp_x" / f"run{i}"
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"status": "completed"}))
        (d / "config.resolved.yaml").write_text(
            f"experiment: {{seed: {i}}}\ndataset: {{name: d}}\nstudent: {{depth: 6, embed_dim: 384}}\n"
            "training: {epochs: 1, precision: bf16}\ndistillation: {objectives: []}\n")
        (d / "provenance.json").write_text(json.dumps({"hardware": {"gpu": {"name": gpu}}}))
        (d / "final_metrics.json").write_text(json.dumps(
            {"reported_checkpoint": "best", "evaluation": {"best": {"test": {"top1": 50.0 + i}}}}))
    summary = summarize(collect(tmp_path, None))
    by_hw = {s["hardware"]: s for s in summary}
    assert set(by_hw) == {"NVIDIA A100-SXM4-80GB", "NVIDIA Thor"}
    assert by_hw["NVIDIA Thor"]["n"] == 2 and by_hw["NVIDIA A100-SXM4-80GB"]["n"] == 1


def test_aggregate_never_pools_learning_rates(tmp_path):
    from distilllab.cli.aggregate import collect, summarize

    for i, lr in enumerate([1e-4, 2.5e-4, 2.5e-4]):
        d = tmp_path / "exp_lr" / f"run{i}"
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"status": "completed"}))
        (d / "config.resolved.yaml").write_text(
            f"experiment: {{seed: {i}}}\ndataset: {{name: d}}\nstudent: {{depth: 4, embed_dim: 192}}\n"
            f"training: {{epochs: 5, precision: bf16, optimizer: {{learning_rate: {lr}}}}}\ndistillation: {{objectives: []}}\n")
        (d / "final_metrics.json").write_text(json.dumps(
            {"reported_checkpoint": "best", "evaluation": {"best": {"test": {"top1": 40.0 + i}}}}))
    by_lr = {s["lr"]: s for s in summarize(collect(tmp_path, None))}
    assert set(by_lr) == {1e-4, 2.5e-4}
    assert by_lr[1e-4]["n"] == 1 and by_lr[2.5e-4]["n"] == 2
    assert by_lr[2.5e-4]["test_top1_mean"] == 41.5


def test_aggregate_never_pools_different_teachers(tmp_path):
    from distilllab.cli.aggregate import collect, summarize

    for i, teacher in enumerate(["deit_tiny_patch16_224", "deit_base_patch16_224"]):
        d = tmp_path / "exp_t" / f"run{i}"
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"status": "completed"}))
        (d / "config.resolved.yaml").write_text(
            f"experiment: {{seed: 0}}\ndataset: {{name: d}}\nteacher: {{architecture: {teacher}}}\n"
            "student: {depth: 4, embed_dim: 192}\ntraining: {epochs: 30, precision: bf16}\ndistillation: {objectives: []}\n")
        (d / "final_metrics.json").write_text(json.dumps(
            {"reported_checkpoint": "best", "evaluation": {"best": {"test": {"top1": 50.0 + i}}}}))
    summary = summarize(collect(tmp_path, None))
    assert sorted(s["teacher"] for s in summary) == ["deit_base_patch16_224", "deit_tiny_patch16_224"]
    assert all(s["n"] == 1 for s in summary)

