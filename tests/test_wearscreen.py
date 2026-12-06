"""Comprehensive unit tests for the wearscreen package."""
from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date, timedelta
import io
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from wearscreen import (
    align_daily_table,
    audit_reading_context,
    benjamini_hochberg,
    circular_shift_p,
    format_summary,
    get_preset,
    list_presets,
    load_daily_csv,
    monthly_shift_screen,
    phase_surrogate_p,
    rank_partial_corr,
    rolling_zscore,
    screen_csv,
    screen_dataframe,
    screen_pooled,
    screen_within_person,
    simulate_wearable_record,
    write_results_csv,
    write_results_json,
)
from wearscreen.cli import main as cli_main


class _MiniDataFrame:
    """Minimal duck-typed DataFrame stand-in to verify pandas-free DataFrame ingestion."""

    def __init__(self, data: dict) -> None:
        self._data = data
        self.columns = list(data.keys())

    def __getitem__(self, key: str):
        return self._data[key]


class TestWearScreenCore(unittest.TestCase):
    def test_rolling_zscore_absorbs_step_change(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(60.0, 2.0, 300)
        x[150:] += 15.0  # large device step jump
        z, _, _ = rolling_zscore(x, window=30, min_prior=7)
        # First min_prior days must be NaN; after 30-day transition mean z returns near zero
        self.assertTrue(np.isnan(z[:7]).all())
        self.assertLess(abs(float(np.nanmean(z[185:]))), 0.25)

    def test_rolling_zscore_handles_constant_and_all_nan(self) -> None:
        z_const, _, _ = rolling_zscore(np.full(50, 5.0), window=30, min_prior=7)
        self.assertTrue(np.isnan(z_const).all())
        z_nan, _, _ = rolling_zscore(np.full(50, np.nan), window=30, min_prior=7)
        self.assertTrue(np.isnan(z_nan).all())

    def test_rank_partial_corr_removes_shared_confounder(self) -> None:
        rng = np.random.default_rng(12)
        conf = rng.standard_normal(400)
        x = 0.8 * conf + 0.3 * rng.standard_normal(400)
        y = 0.8 * conf + 0.3 * rng.standard_normal(400)
        rho_raw, _, _ = rank_partial_corr(x, y)
        rho_adj, _, _ = rank_partial_corr(x, y, covariates=conf)
        self.assertGreater(rho_raw, 0.70)
        self.assertLess(abs(rho_adj), 0.15)

    def test_exact_fft_and_random_circular_shift_agree(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.standard_normal(500)
        y = 0.35 * x + rng.standard_normal(500)
        rho, ex, ey = rank_partial_corr(x, y)
        self.assertGreater(rho, 0.25)
        p_fft = circular_shift_p(ex, ey, min_shift=30, n_perm=None)
        p_rand = circular_shift_p(ex, ey, min_shift=30, n_perm=1000, rng=np.random.default_rng(7))
        p_surr = phase_surrogate_p(ex, ey, n_surrogates=2000, rng=np.random.default_rng(7))
        self.assertLess(p_fft, 0.005)
        self.assertLess(p_rand, 0.005)
        self.assertLess(p_surr, 0.002)

    def test_benjamini_hochberg_and_yekutieli(self) -> None:
        pvals = [0.0005, 0.015, 0.04, 0.40, 0.80]
        bh = benjamini_hochberg(pvals, q=0.05, arbitrary_dependence=False)
        by = benjamini_hochberg(pvals, q=0.05, arbitrary_dependence=True)
        self.assertTrue(bh[0] and bh[1])
        self.assertFalse(bh[3] or bh[4])
        # BY is strictly more conservative than BH
        self.assertTrue(by[0])
        self.assertLessEqual(int(by.sum()), int(bh.sum()))

    def test_null_calibration_under_drift(self) -> None:
        sim = simulate_wearable_record(n_days=900, planted_couplings={}, seed=101)
        res = screen_within_person(
            raw_matrix=sim["raw"],
            metric_names=sim["metric_names"],
            weekdays=sim["weekdays"],
            families=sim["families"],
            min_overlap=250,
        )
        self.assertEqual(res["n_survived"], 0)

    def test_recovers_planted_candidate_with_preset_and_surrogates(self) -> None:
        sim = simulate_wearable_record(n_days=1460, seed=20261201)
        preset = get_preset("apple_watch")
        res = screen_within_person(
            raw_matrix=sim["raw"],
            metric_names=sim["metric_names"],
            weekdays=sim["weekdays"],
            families=preset["families"],
            definitional_rules=preset["definitional_rules"],
            contextual_rules=preset["contextual_rules"],
        )
        cands = {(s["x"], s["y"], s["lag"]) for s in res["survivors"] if s["category"] == "candidate"}
        self.assertTrue(
            ("rhr", "ambient_noise", 0) in cands or ("ambient_noise", "rhr", 0) in cands
        )

    def test_screen_pooled_recovers_multi_participant_signal(self) -> None:
        metrics = [("steps", "activity"), ("alcohol", "intake"), ("rhr", "cardiac"), ("noise", "audio")]
        families = dict(metrics)
        records = []
        for idx in range(10):
            sim = simulate_wearable_record(
                n_days=180,
                metrics=metrics,
                planted_couplings={("alcohol", "rhr"): 0.35},
                wear_rate=0.85,
                seed=300 + idx,
            )
            records.append((sim["raw"], sim["weekdays"]))
        res = screen_pooled(
            records=records,
            metric_names=[m[0] for m in metrics],
            families=families,
            min_days=40,
            min_participants=5,
            n_perm=500,
            rng=np.random.default_rng(99),
        )
        pairs = {(frozenset((s["x"], s["y"])), s["lag"]) for s in res["survivors"] if s["lag"] == 0}
        found = any({s["x"], s["y"]} == {"alcohol", "rhr"} and s["lag"] == 0 for s in res["survivors"])
        self.assertTrue(found, f"Expected pooled alcohol<->rhr survival, got {res['survivors']}")
        self.assertGreaterEqual(len(pairs), 1)

    def test_monthly_shift_screen_detects_sustained_shift(self) -> None:
        rng = np.random.default_rng(19)
        d0 = date(2024, 1, 1)
        dates = [d0 + timedelta(days=i) for i in range(450)]
        vals = rng.normal(66.0, 1.5, len(dates))
        vals[-95:] -= 8.0  # sustained ~3-month drop
        events = monthly_shift_screen(dates, vals)
        self.assertGreaterEqual(len(events), 2)
        self.assertTrue(all(e["robust_z"] <= -3.0 for e in events))


class TestWearScreenIOAndContext(unittest.TestCase):
    def test_align_daily_table_fills_calendar_gaps_and_deduplicates(self) -> None:
        # Day 0, Day 1 (duplicate), Day 5 (4-day gap)
        dates = ["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-06"]
        cols = {"rhr": [60.0, 62.0, 66.0, 61.0], "steps": [5000, 6000, 8000, 7000]}
        aligned = align_daily_table(dates, cols)
        self.assertEqual(aligned["n_calendar_days"], 6)
        self.assertEqual(aligned["n_filled_gap_days"], 3)
        raw = aligned["raw"]
        self.assertEqual(raw[1, 0], 64.0)  # median of duplicate 62 & 66
        self.assertTrue(np.isnan(raw[2:5, :]).all())  # Jan 3-5 filled with NaN

    def test_screen_csv_and_dataframe_and_exports(self) -> None:
        sim = simulate_wearable_record(n_days=500, seed=20261201)
        raw = sim["raw"]
        names = sim["metric_names"]
        dates = sim["dates"]

        with tempfile.TemporaryDirectory() as td:
            csv_path = pathlib.Path(td) / "watch.csv"
            with csv_path.open("w", encoding="utf-8") as f:
                f.write("date," + ",".join(names) + "\n")
                for i, d in enumerate(dates):
                    # Omit every 15th row to test automatic calendar-day gap filling
                    if i % 15 == 0:
                        continue
                    vals = ["" if np.isnan(raw[i, j]) else f"{raw[i, j]:.4f}" for j in range(len(names))]
                    f.write(d.isoformat() + "," + ",".join(vals) + "\n")

            loaded = load_daily_csv(csv_path)
            self.assertGreater(loaded["n_filled_gap_days"], 0)
            res_csv = screen_csv(csv_path, preset="apple_watch", min_overlap=180)
            summary = format_summary(res_csv)
            self.assertIn("Tests evaluated:", summary)
            self.assertGreater(res_csv["n_tests"], 0)

            out_json = pathlib.Path(td) / "out.json"
            out_csv = pathlib.Path(td) / "out.csv"
            write_results_json(res_csv, out_json)
            write_results_csv(res_csv, out_csv)
            self.assertTrue(out_json.exists() and out_csv.exists())

            df = _MiniDataFrame({"date": dates, **{n: raw[:, j] for j, n in enumerate(names)}})
            res_df = screen_dataframe(df, preset="apple_watch", min_overlap=180)
            self.assertEqual(res_df["n_tests"], res_csv["n_tests"])

    def test_presets_metadata(self) -> None:
        self.assertIn("apple_watch", list_presets())
        self.assertIn("fitbit_pmdata", list_presets())
        with self.assertRaises(ValueError):
            get_preset("unknown_device")

    def test_audit_reading_context_detects_prior_hour_confounding(self) -> None:
        # Synthetic opportunistic-sampling scenario mirroring Fig. 4:
        # True low-HRV probability is driven by prior-60-min walking, NOT noise directly;
        # prior-5-min walking is near zero (stillness-triggered) while noise tracks prior-60-min walking.
        rng = np.random.default_rng(2026)
        n = 1500
        days = rng.integers(0, 300, size=n)
        steps60 = np.exp(rng.normal(5.6, 1.3, size=n))  # wide range from sedentary to active walking
        steps5 = rng.poisson(2.0, size=n).astype(float)  # watch waited for stillness
        noise = 58.0 + 3.2 * np.log1p(steps60) + rng.normal(0.0, 3.5, size=n)
        logit_p = -3.2 + 0.48 * np.log1p(steps60)  # zero true direct effect of noise
        prob = 1.0 / (1.0 + np.exp(-logit_p))
        is_low = rng.random(n) < prob
        tod = rng.integers(0, 5, size=n)

        res = audit_reading_context(
            day_ids=days,
            is_low=is_low,
            exposure=noise,
            prior_activity_short=steps5,
            prior_activity_full=steps60,
            time_of_day=tod,
            n_boot=200,
            rng=np.random.default_rng(11),
        )
        models = res["logistic_models"]
        # Unadjusted OR looks strongly positive; 5-min adjustment barely removes it; 60-min removes >70%
        self.assertGreater(models["exposure_baseline"]["or_per_unit"], 1.30)
        self.assertLess(models["plus_short_activity"]["share_of_log_or_removed"], 0.25)
        self.assertGreater(models["plus_full_activity"]["share_of_log_or_removed"], 0.70)
        # Within sedentary stratum (<300 steps), Q4-Q1 CI should cross zero
        sed = res["by_activity_stratum"][0]
        self.assertIsNotNone(sed["q4_minus_q1_ci"])
        self.assertLessEqual(sed["q4_minus_q1_ci"][0], 0.0)
        self.assertGreaterEqual(sed["q4_minus_q1_ci"][1], 0.0)

    def test_cli_demo_and_run_smoke(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli_main(["demo"]), 0)
        self.assertIn("Synthetic Smartwatch Quickstart Demo", buf.getvalue())
        sample_csv = pathlib.Path(__file__).resolve().parents[1] / "examples" / "sample_daily_watch.csv"
        self.assertTrue(sample_csv.exists())
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            self.assertEqual(cli_main(["run", str(sample_csv), "--preset", "apple_watch"]), 0)
        self.assertIn("gap days filled with NaN", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
