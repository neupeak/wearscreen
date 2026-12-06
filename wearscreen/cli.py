"""Command-line interface for wearscreen (`wearscreen demo | run | verify | benchmark`)."""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time
import tracemalloc
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import spearmanr

from . import __version__
from .core import benjamini_hochberg, monthly_shift_screen, screen_within_person
from .io import format_summary, screen_csv, write_results_csv, write_results_json
from .presets import get_preset, list_presets
from .synthetic import DEFAULT_METRICS, simulate_wearable_record


def _classify_synthetic_relation(
    x: str,
    y: str,
    lag: int,
    planted: Dict[Tuple[str, str], float],
) -> str:
    """Label how a surviving synthetic pair relates to the planted simulation graph."""
    if lag == 0 and ((x, y) in planted or (y, x) in planted):
        return "planted"
    # Build undirected adjacency of planted same-day couplings to flag 2-hop transitive chains
    adj: Dict[str, Set[str]] = {}
    for a, b in planted:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    if lag == 0 and (adj.get(x, set()) & adj.get(y, set())):
        return "indirect 2-hop chain"
    if lag == 1 and ((x, y) in planted or (y, x) in planted):
        return "AR(1) lag carryover"
    return "chance FP (within 5% FDR)"


def cmd_demo(_args: argparse.Namespace) -> int:
    """Run a 5-second synthetic smartwatch demo comparing raw Spearman vs wearscreen."""
    sim = simulate_wearable_record(n_days=1460, seed=20261201)
    raw = sim["raw"]
    names: List[str] = sim["metric_names"]  # type: ignore[assignment]
    planted: Dict[Tuple[str, str], float] = sim["planted_couplings"]  # type: ignore[assignment]
    preset = get_preset("apple_watch")

    raw_p: List[float] = []
    n_days, m = raw.shape  # type: ignore[union-attr]
    for i in range(m):
        for j in range(m):
            for lag in (0, 1):
                if i == j or (lag == 0 and i > j):
                    continue
                x, y = raw[: n_days - lag, i], raw[lag:, j]  # type: ignore[index]
                ok = ~np.isnan(x) & ~np.isnan(y)
                if ok.sum() >= 300:
                    raw_p.append(float(spearmanr(x[ok], y[ok])[1]))
    naive_fdr = int(benjamini_hochberg(raw_p, q=0.05).sum())

    res = screen_within_person(
        raw_matrix=raw,  # type: ignore[arg-type]
        metric_names=names,
        weekdays=sim["weekdays"],  # type: ignore[arg-type]
        families=sim["families"],  # type: ignore[arg-type]
        steps_metric="steps",
        definitional_rules=preset["definitional_rules"],  # type: ignore[arg-type]
        contextual_rules=preset["contextual_rules"],  # type: ignore[arg-type]
    )

    print(f"wearscreen v{__version__} — Synthetic Smartwatch Quickstart Demo")
    print("=" * 72)
    print(f"Synthetic record:            {n_days} calendar days, {m} daily metrics (zero personal data)")
    print(f"Planted direct couplings:    {len(planted)} (with seasonal drift, device jumps & wear gaps)")
    print(f"Pairwise tests evaluated:    {res['n_tests']}")
    print(f"  Raw Spearman + BH-FDR 5%:  {naive_fdr} declared (drift/hardware false alarms)")
    print(f"  wearscreen + BH-FDR 5%:    {res['n_pass_fdr']} pass FDR")
    print(f"  wearscreen full survivors: {res['n_survived']} ({res['by_category']})\n")
    print("Surviving associations (annotated against known synthetic ground truth):")
    for s in sorted(res["survivors"], key=lambda r: -abs(float(r["rho"]))):  # type: ignore[arg-type]
        arrow = "-> next-day" if s["lag"] else "<->"
        pair_str = f"{s['x']} {arrow} {s['y']}"
        rel = _classify_synthetic_relation(str(s["x"]), str(s["y"]), int(s["lag"]), planted)
        print(
            f"  [{s['category']:<12s}] {pair_str:<32s} "
            f"rho = {float(s['rho']):+.2f} ({float(s['rho_half1']):+.2f} / {float(s['rho_half2']):+.2f}), "
            f"p = {float(s['p']):.4f}  [{rel}]"
        )

    # Companion Step 1 multi-month shift detector demonstration
    rng = np.random.default_rng(7)
    rhr_series = rng.normal(66.0, 1.5, n_days)
    rhr_series[-95:] -= 8.5  # sustained ~3-month fitness reduction
    shifts = monthly_shift_screen(sim["dates"], rhr_series)  # type: ignore[arg-type]
    print("\nCompanion monthly shift check (planted -8.5 bpm drop in final ~3 months):")
    print(f"  Flagged months: {[e['month'] for e in shifts]} (robust z = {[round(float(e['robust_z']), 1) for e in shifts]})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Screen a daily wearable CSV file using the six-step pipeline."""
    result = screen_csv(
        args.csv_path,
        date_col=args.date_col,
        metric_cols=args.metrics,
        preset=args.preset,
        steps_metric=None if args.no_steps_control else args.steps_metric,
        window=args.window,
        min_overlap=args.min_overlap,
        fdr_q=args.fdr_q,
        min_rho=args.min_rho,
        null_method=args.null_method,
    )
    print(format_summary(result))
    if args.out:
        write_results_json(result, args.out, include_all_tests=args.include_all_tests)
        print(f"\nSaved JSON report to {args.out}")
    if args.csv_out:
        write_results_csv(result, args.csv_out, survivors_only=not args.include_all_tests)
        print(f"Saved CSV table to {args.csv_out}")
    return 0


def _run_latency_benchmark(reps: int = 15) -> Dict[str, object]:
    metrics_19 = list(DEFAULT_METRICS) + [
        ("flights", "activity"),
        ("stair_up", "gait"),
        ("walk_asym", "gait"),
        ("spo2", "spo2"),
        ("sunshine", "weather"),
        ("daylight", "light"),
    ]
    configs = [
        ("full_screen_1yr_19metrics", 365, metrics_19, 150),
        ("full_screen_3yr_19metrics", 1095, metrics_19, 300),
        ("full_screen_7_5yr_19metrics", 2726, metrics_19, 300),
    ]
    out: Dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "benchmarks": {},
    }
    for label, n_days, metrics, min_ov in configs:
        rec = simulate_wearable_record(n_days=n_days, metrics=metrics, wear_rate=0.62, seed=20261202)
        first = screen_within_person(
            rec["raw"], rec["metric_names"], rec["weekdays"],  # type: ignore[arg-type]
            families=rec["families"], min_overlap=min_ov,  # type: ignore[arg-type]
        )
        tracemalloc.start()
        _ = screen_within_person(
            rec["raw"], rec["metric_names"], rec["weekdays"],  # type: ignore[arg-type]
            families=rec["families"], min_overlap=min_ov,  # type: ignore[arg-type]
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times_ms = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = screen_within_person(
                rec["raw"], rec["metric_names"], rec["weekdays"],  # type: ignore[arg-type]
                families=rec["families"], min_overlap=min_ov,  # type: ignore[arg-type]
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times_ms)
        n_tests = int(first["n_tests"])
        out["benchmarks"][label] = {  # type: ignore[index]
            "calendar_days": n_days,
            "n_metrics": len(metrics),
            "n_tests": n_tests,
            "median_ms": round(float(np.median(arr)), 1),
            "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        }
    return out


def cmd_benchmark(args: argparse.Namespace) -> int:
    print(json.dumps(_run_latency_benchmark(reps=args.reps), indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """One-command reviewer verification: unit tests + null drift check + CPU latency benchmark."""
    print(f"wearscreen v{__version__} — Verification Suite")
    print("=" * 72)

    # 1. Unit tests (discover if running from source tree)
    pkg_root = pathlib.Path(__file__).resolve().parents[1]
    tests_dir = pkg_root / "tests"
    tests_ok = True
    if tests_dir.is_dir():
        print("[1/3] Running unit tests...")
        suite = unittest.defaultTestLoader.discover(str(tests_dir))
        runner = unittest.TextTestRunner(verbosity=1)
        res = runner.run(suite)
        tests_ok = res.wasSuccessful()
        if not tests_ok:
            print("FAILED: unit tests did not pass.")
            return 1
    else:
        print("[1/3] Installed wheel mode (tests/ directory not bundled); skipping unittest discovery.")

    # 2. Global-null drift calibration check across multiple synthetic wearers
    n_null_reps = 5 if args.quick else 10
    print(f"\n[2/3] Checking null calibration under drift + device jumps ({n_null_reps} synthetic 3-yr records)...")
    raw_hits_total = 0
    screen_hits_total = 0
    for seed in range(500, 500 + n_null_reps):
        sim = simulate_wearable_record(n_days=1095, planted_couplings={}, seed=seed)
        raw = sim["raw"]
        n_days, m = raw.shape  # type: ignore[union-attr]
        raw_p = []
        for i in range(m):
            for j in range(i + 1, m):
                ok = ~np.isnan(raw[:, i]) & ~np.isnan(raw[:, j])  # type: ignore[index]
                if ok.sum() >= 250:
                    raw_p.append(float(spearmanr(raw[ok, i], raw[ok, j])[1]))  # type: ignore[index]
        raw_hits_total += int(benjamini_hochberg(raw_p, q=0.05).sum())
        out = screen_within_person(
            raw, sim["metric_names"], sim["weekdays"],  # type: ignore[arg-type]
            families=sim["families"], min_overlap=250,  # type: ignore[arg-type]
        )
        screen_hits_total += int(out["n_survived"])
    print(f"      Raw Spearman + BH-FDR false alarms: {raw_hits_total / n_null_reps:.1f} per record")
    print(f"      wearscreen survivors under null:    {screen_hits_total / n_null_reps:.2f} per record")

    # 3. Single-core latency & memory benchmark
    reps = 5 if args.quick else 10
    print(f"\n[3/3] Measuring single-core FFT latency & peak memory ({reps} reps)...")
    bench = _run_latency_benchmark(reps=reps)
    for label, stats in bench["benchmarks"].items():  # type: ignore[union-attr]
        print(
            f"      {label:<30s}: {stats['median_ms']:>6.1f} ms "
            f"({stats['n_tests']} tests, {stats['peak_memory_mb']:.2f} MB peak)"
        )

    passed = tests_ok and (screen_hits_total / n_null_reps <= 0.5)
    print("\n" + ("ALL VERIFICATION CHECKS PASSED." if passed else "VERIFICATION FAILED."))
    return 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wearscreen",
        description="Six-step within-person association screening for longitudinal consumer wearable data.",
    )
    parser.add_argument("--version", action="version", version=f"wearscreen {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a 5-second synthetic smartwatch demonstration.")
    p_demo.set_defaults(func=cmd_demo)

    p_run = sub.add_parser("run", help="Screen a daily wearable CSV file (auto-fills missing calendar days).")
    p_run.add_argument("csv_path", help="Path to a daily CSV with a YYYY-MM-DD date column and numeric metrics.")
    p_run.add_argument("--date-col", default="date", help="Name of the calendar date column (default: date).")
    p_run.add_argument("--metrics", nargs="+", default=None, help="Optional subset of metric columns to screen.")
    p_run.add_argument(
        "--preset",
        choices=list_presets(),
        default=None,
        help="Optional device preset supplying metric families and definitional/contextual filter rules.",
    )
    p_run.add_argument("--steps-metric", default="steps", help="Column name for daily step adjustment (default: steps).")
    p_run.add_argument("--no-steps-control", action="store_true", help="Disable daily step-count adjustment.")
    p_run.add_argument("--window", type=int, default=30, help="Rolling personal baseline window in calendar days (default: 30).")
    p_run.add_argument("--min-overlap", type=int, default=300, help="Minimum overlapping valid days per pair (default: 300).")
    p_run.add_argument("--fdr-q", type=float, default=0.05, help="Benjamini-Hochberg FDR threshold (default: 0.05).")
    p_run.add_argument("--min-rho", type=float, default=0.10, help="Minimum absolute partial correlation (default: 0.10).")
    p_run.add_argument(
        "--null-method",
        choices=["circular_shift", "phase_surrogate", "parametric_t"],
        default="circular_shift",
        help="Significance testing method (default: circular_shift).",
    )
    p_run.add_argument("--out", default=None, help="Optional path to write JSON summary report.")
    p_run.add_argument("--csv-out", default=None, help="Optional path to write surviving pairs as CSV.")
    p_run.add_argument("--include-all-tests", action="store_true", help="Include non-surviving pairs in exported JSON/CSV.")
    p_run.set_defaults(func=cmd_run)

    p_ver = sub.add_parser("verify", help="Run unit tests, null-drift calibration check, and latency benchmark.")
    p_ver.add_argument("--quick", action="store_true", help="Use fewer repetitions for faster CI checks.")
    p_ver.set_defaults(func=cmd_verify)

    p_bench = sub.add_parser("benchmark", help="Measure single-core FFT screening latency and peak memory.")
    p_bench.add_argument("--reps", type=int, default=15, help="Timing repetitions per configuration (default: 15).")
    p_bench.set_defaults(func=cmd_benchmark)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
