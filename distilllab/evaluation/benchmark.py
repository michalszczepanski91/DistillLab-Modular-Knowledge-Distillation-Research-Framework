"""Synchronized inference benchmarking (latency, throughput, peak memory).

Protocol: model in eval mode, inputs pre-allocated on device, ``warmup_iters`` untimed
iterations, then ``iters`` timed iterations; on CUDA each iteration is timed with CUDA events
after a ``torch.cuda.synchronize()``. Peak memory = ``torch.cuda.max_memory_allocated`` (PyTorch
caching-allocator view; on Jetson the GPU shares system memory). Results always carry hardware,
precision, input shape, execution mode and software versions.
"""
from __future__ import annotations

import statistics
import time
from typing import Any

import torch
import torch.nn as nn

from distilllab.training.precision import autocast_context
from distilllab.tracking.provenance import environment_info, hardware_info


@torch.no_grad()
def benchmark_inference(model: nn.Module, input_shape: tuple[int, ...], batch_sizes: list[int],
                        device: torch.device, precision: str = "bf16", warmup_iters: int = 20,
                        iters: int = 100) -> dict[str, Any]:
    model.eval()
    results = []
    for bs in batch_sizes:
        x = torch.randn((bs, *input_shape), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        with autocast_context(device, precision):
            for _ in range(warmup_iters):
                model(x)
            times_ms = []
            for _ in range(iters):
                if device.type == "cuda":
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    model(x)
                    end.record()
                    end.synchronize()
                    times_ms.append(start.elapsed_time(end))
                else:
                    t0 = time.perf_counter()
                    model(x)
                    times_ms.append((time.perf_counter() - t0) * 1e3)
        times_ms.sort()
        mean = statistics.fmean(times_ms)
        r = {
            "batch_size": bs,
            "latency_ms_mean": mean,
            "latency_ms_median": statistics.median(times_ms),
            "latency_ms_p90": times_ms[int(0.9 * (len(times_ms) - 1))],
            "latency_ms_std": statistics.pstdev(times_ms),
            "throughput_img_s": bs / (mean / 1e3),
        }
        if device.type == "cuda":
            r["peak_memory_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        results.append(r)
    return {
        "results": results,
        "precision": precision,
        "input_shape": list(input_shape),
        "execution_mode": "pytorch eager, torch.no_grad, eval mode",
        "warmup_iters": warmup_iters,
        "iters": iters,
        "device": str(device),
        "hardware": hardware_info(),
        "software": environment_info(),
    }
