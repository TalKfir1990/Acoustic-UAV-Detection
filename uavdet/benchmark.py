"""Inference latency (batch size 1, host CPU) and model size."""

from __future__ import annotations

import os
import platform
import time

import numpy as np

WARMUP_RUNS = 10
REPETITIONS = 100


def measure_latency(fn, warmup: int = WARMUP_RUNS, repetitions: int = REPETITIONS) -> dict:
    """Time repeated calls of ``fn`` (models already loaded) and summarize in milliseconds."""
    for _ in range(warmup):
        fn()
    times = np.empty(repetitions, dtype=np.float64)
    for i in range(repetitions):
        start = time.perf_counter_ns()
        fn()
        times[i] = (time.perf_counter_ns() - start) / 1e6
    return {
        "mean_ms": float(times.mean()), "median_ms": float(np.median(times)), "std_ms": float(times.std()),
        "p95_ms": float(np.percentile(times, 95)), "warmup_runs": warmup, "repetitions": repetitions,
    }


def file_size_bytes(path) -> int:
    return int(os.path.getsize(path))


def environment() -> dict:
    return {"platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "cpu_count": os.cpu_count()}
