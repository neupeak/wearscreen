"""Reproducible single-user CPU latency and peak memory benchmark for wearscreen.

Usage (from doc/paper/package):
    python3 examples/benchmark_latency.py
"""
from __future__ import annotations

import json
import pathlib
import platform
import sys
import time
import tracemalloc
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from wearscreen import screen_within_person, simulate_wearable_record
from wearscreen.synthetic import DEFAULT_METRICS

METRICS_19 = DEFAULT_METRICS + [
    ("flights", "activity"),
    ("stair_up", "gait"),
    ("walk_asym", "gait"),
    ("spo2", "spo2"),
    ("sunshine", "weather"),
    ("daylight", "light"),
]


def run_benchmark(reps: int = 25) -> dict:
    configs = [
        ("single_pair_1yr", 365, METRICS_19[:3], 120),
        ("full_screen_1yr_19metrics", 365, METRICS_19, 150),
        ("full_screen_3yr_19metrics", 1095, METRICS_19, 300),
        ("full_screen_7_5yr_19metrics", 2726, METRICS_19, 300),
    ]
    results = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "benchmarks": {},
    }
    for label, n_days, metrics, min_ov in configs:
        rec = simulate_wearable_record(n_days=n_days, metrics=metrics, wear_rate=0.62, seed=20261202)
        out = screen_within_person(
            rec["raw"], rec["metric_names"], rec["weekdays"],
            families=rec["families"], min_overlap=min_ov,
        )
        tracemalloc.start()
        _ = screen_within_person(
            rec["raw"], rec["metric_names"], rec["weekdays"],
            families=rec["families"], min_overlap=min_ov,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times_ms = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = screen_within_person(
                rec["raw"], rec["metric_names"], rec["weekdays"],
                families=rec["families"], min_overlap=min_ov,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        n_tests = int(out["n_tests"])
        results["benchmarks"][label] = {
            "calendar_days": n_days,
            "n_metrics": len(metrics),
            "n_tests": n_tests,
            "median_ms": round(float(np.median(arr)), 2),
            "iqr_ms": [round(float(np.percentile(arr, 25)), 2), round(float(np.percentile(arr, 75)), 2)],
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "per_pair_us": round(float(np.median(arr) * 1000.0 / max(n_tests, 1)), 1),
            "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
