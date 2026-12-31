# `wearscreen` — Within-Person Association Screening for Longitudinal Wearable Data

[![CI](https://github.com/neupeak/wearscreen/actions/workflows/ci.yml/badge.svg)](https://github.com/neupeak/wearscreen/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24893357.svg)](https://doi.org/10.5281/zenodo.24893357)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**English** | [简体中文](README_zh.md)

`wearscreen` is a lightweight, NumPy/SciPy-only Python toolkit accompanying the manuscript:

> **Separating signal from artifact in intensive longitudinal wearable data: a simulation benchmark and empirical validation of the wearscreen screening framework**  
> Tingxin Wu, Tiefeng Xiao, Zhongqun Zhu

Directly correlating daily smartwatch metrics produces high false-positive rates (50%–80% in realistic records) through seasonal drift, watch upgrades, multiplicity, opportunistic sampling, and definitional overlap. `wearscreen` implements a fast **six-step within-person screening pipeline** (matching **Figure 1E** of the manuscript):

1. **Rolling personal baseline (`rolling_zscore` + `monthly_shift_screen`)** — scores each day as a within-person z-score against the wearer's own preceding 30 calendar days, removing slow seasonal drift and hardware step-jumps while a companion monthly median-absolute-deviation screen watches for genuine multi-month shifts.
2. **Rank partial correlation (`rank_partial_corr`)** — adjusts rank-transformed daily pairs for day-of-week schedules, daily physical activity (`steps`), and today's outcome baseline ($Y_d$) when testing next-day lags ($X_d \to Y_{d+1}$).
3. **Autocorrelation-preserving inference (`circular_shift_p` / `phase_surrogate_p`)** — computes two-sided *p*-values via exact $O(n \log n)$ FFT circular shifts or phase-randomized Fourier surrogates, keeping serial autocorrelation intact.
4. **Multiplicity control (`benjamini_hochberg`)** — controls the false discovery rate (Benjamini–Hochberg at $q = 0.05$, with optional Benjamini–Yekutieli arbitrary-dependence control) across every tested pair and lag.
5. **Effect-size and temporal-stability gating** — requires $|\rho| \ge 0.10$ and split-half agreement (same sign and $|\rho| \ge 0.05$ in both the first and second halves of overlapping days).
6. **Mechanism filtering and opportunistic-sensor audit (`presets` + `audit_reading_context`)** — separates same-domain, definitional, and routine-context co-occurrences from unexplained cross-domain candidates, and audits stillness-triggered reading streams (such as Apple Watch HRV) against full preceding-hour walking via day-clustered bootstraps and logistic regression.

On a single laptop CPU core (Apple Silicon, Python / NumPy), `wearscreen` needs **~0.3–0.7 ms per test** and screens all ~500 tests across 19 metrics in **126 ms** (1-year record, 0.43 MB peak memory) to **362 ms** (7.5-year record, 1.73 MB peak memory).

---

## Installation

```bash
pip install -e .
```

Zero third-party dependencies beyond `numpy>=1.24` and `scipy>=1.10` (`pandas` is optional; DataFrames are supported via duck-typing if already installed).

---

## 10-Second Reviewer Verification (Zero Personal Data)

Every check below runs exclusively on synthetic smartwatch data bundled with the package:

```bash
# One-command verification: unit tests + null-drift calibration + CPU latency/memory benchmark
wearscreen verify

# Or without installing via pip:
python3 -m wearscreen verify
```

You can also run each component individually:

```bash
wearscreen demo                                                        # 5-second synthetic demo (raw vs wearscreen + monthly shifts)
wearscreen run examples/sample_daily_watch.csv --preset apple_watch    # Screen a bundled 4-year synthetic CSV with gap-day auto-filling
python3 examples/benchmark_latency.py                                  # Single-core latency & peak memory benchmark
python3 -m unittest discover -s tests -v                               # Full unit test suite
```

---

## Screening Your Own Daily Wearable CSV (CLI)

Any daily summary table with a `YYYY-MM-DD` date column and numeric metric columns can be screened directly. Missing calendar days (e.g., non-wear gaps) are **automatically filled with `NaN`** so the 30-day rolling baseline always references 30 true calendar days rather than 30 worn rows:

```bash
wearscreen run path/to/daily_metrics.csv \
  --date-col date \
  --preset apple_watch \
  --out report.json \
  --csv-out survivors.csv
```

Built-in presets: `apple_watch`, `fitbit_pmdata` (or omit `--preset` for generic daily metrics).

---

## Python API Quick Reference

### 1. Screen a CSV or pandas DataFrame
```python
from wearscreen import format_summary, screen_csv, screen_dataframe

res = screen_csv("examples/sample_daily_watch.csv", preset="apple_watch")
print(format_summary(res))

# Also works with any pandas/polars DataFrame (no pandas dependency required):
# res = screen_dataframe(df, date_col="date", preset="apple_watch")
```

### 2. Multi-participant pooled screen (short records, e.g., PMData Fitbit cohort)
```python
from wearscreen import get_preset, screen_pooled

preset = get_preset("fitbit_pmdata")
pooled = screen_pooled(
    records=[(raw_p1, weekdays_p1), (raw_p2, weekdays_p2), ...],
    metric_names=metric_names,
    families=preset["families"],
    definitional_rules=preset["definitional_rules"],
    contextual_rules=preset["contextual_rules"],
    min_days=40,
    min_participants=5,
)
```

### 3. Companion monthly multi-month shift detector
```python
from wearscreen import monthly_shift_screen

events = monthly_shift_screen(dates, daily_rhr_values)
# Flag sustained physiological shifts (e.g., >= 3 consecutive flagged months)
```

### 4. Step 6 reading-level opportunistic-sampling context audit (Figure 5)
```python
from wearscreen import audit_reading_context

audit = audit_reading_context(
    day_ids=reading_dates,
    is_low=sdnn_z_below_minus_0_5,
    exposure=prior_60min_noise_dba,
    prior_activity_short=prior_5min_steps,
    prior_activity_full=prior_60min_steps,
    time_of_day=hour_bin,
    exposure_unit=10.0,
)
print(audit["logistic_models"]["plus_short_activity"]["share_of_log_or_removed"])
print(audit["logistic_models"]["plus_full_activity"]["share_of_log_or_removed"])
```

---

## Reproducing the Paper's Analyses

In the accompanying study repository (`code/`), every numerical result, table, and figure is generated deterministically from fixed seeds:

| Study pillar | Scripts (`code/`) | Inputs & runtime | Outputs |
| :--- | :--- | :--- | :--- |
| **1. Package self-test & latency** | `tests/`, `examples/` | Zero personal data (~5 s) | Unit tests, synthetic demo, CPU/memory benchmarks |
| **2. Core & extended simulations (ADEMP)** | `simulation.py`, `simulation_benchmark.py`, `simulation_extensions.py`, `sensitivity_checks.py` | Zero personal data (~5 min) | **Fig. 1**, **Fig. 2**, **Tables 1–2**, Additional file 1 Section 1 (**Fig. S1**) |
| **2b. REML mixed-model validation (optional)** | `lmm_reml_validation.py` (requires `statsmodels>=0.14`) | Zero personal data (~2.5 min) | REML refits of the Extension 1B mixed-model comparators on identical cohorts (Additional file 1 **Table S5b**) |
| **3. Dual-cohort Fitbit validation (N=87)** | `pmdata_replication.py`, `lifesnaps_replication.py` | Public PMData (`https://osf.io/vx4bk`) & LifeSnaps (`10.5281/zenodo.7229547`; ~11 s total) | **Fig. 3**, **Table 3**, Additional file 1 Section 2 & **Fig. S6** |
| **4. 7.5-year Apple Watch development record** | `extract.py`, `analysis.py`, `sensitivity_checks.py`, `fig_manuscript.py`, `figures.py`, `tables.py` | Local Apple Health `export.xml` + Open-Meteo ERA5 (~90 s; raw personal export not distributed) | **Figs. 4–5**, **Tables 4–5**, Additional file 1 Sections 3–4 (**Figs. S2–S5**, **Tables S9–S12**) |

---

## Citation

If you use `wearscreen` in your research, please cite the accompanying manuscript and archived software release (see [`CITATION.cff`](CITATION.cff)):

> Wu, T., Xiao, T., Chen, H., Zhu, Z. & Zhang, H. Separating signal from artifact in intensive longitudinal wearable data: a simulation benchmark and empirical validation of the wearscreen screening framework. Manuscript submitted (2026).

## License

MIT License (see [`LICENSE`](LICENSE)).
