"""Step 6 reading-level measurement-context audit for opportunistic wearable sensors."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _fit_logistic_beta(X: np.ndarray, y: np.ndarray, max_iter: int = 15, ridge: float = 1e-8) -> np.ndarray:
    """Fast iteratively reweighted least squares (IRLS) solver for binary logistic regression."""
    p = X.shape[1]
    beta = np.zeros(p, dtype=float)
    eye = ridge * np.eye(p)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(pr * (1.0 - pr), 1e-12, None)
        hess = X.T @ (X * w[:, None]) + eye
        grad = X.T @ (y - pr)
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta


def audit_reading_context(
    day_ids: Sequence[object],
    is_low: Sequence[object],
    exposure: Sequence[float],
    prior_activity_short: Sequence[float],
    prior_activity_full: Sequence[float],
    time_of_day: Optional[Sequence[object]] = None,
    exposure_unit: float = 10.0,
    activity_bins: Sequence[Tuple[float, float]] = ((0.0, 300.0), (300.0, 1000.0), (1000.0, float("inf"))),
    min_cell_n: int = 20,
    n_boot: int = 500,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Audit whether an apparent reading-level exposure gradient reflects preceding-hour activity carryover.

    Mirrors the Step 6 sensor-context check from the manuscript (Fig. 4 and Supplementary Tables 1-2):
      1. Compares low-reading rates between the highest (Q4) and lowest (Q1) exposure quartiles,
         both overall and stratified by full-window prior activity (e.g., prior 60-minute Watch steps),
         with day-clustered bootstrap 95% confidence intervals.
      2. Fits day-clustered logistic regressions of low-reading status on exposure (per `exposure_unit`),
         sequentially adjusting for optional time-of-day strata, short-window activity (`log1p`, e.g., 5 min),
         and full-window activity (`log1p`, e.g., 60 min), reporting the percentage of the exposure log odds
         ratio removed by each window.
    """
    gen = np.random.default_rng() if rng is None else rng
    days_arr = np.asarray(day_ids)
    y = np.asarray(is_low, dtype=float)
    exp_arr = np.asarray(exposure, dtype=float)
    act_short = np.asarray(prior_activity_short, dtype=float)
    act_full = np.asarray(prior_activity_full, dtype=float)

    n = len(y)
    if not (len(days_arr) == len(exp_arr) == len(act_short) == len(act_full) == n):
        raise ValueError("All input sequences must have the same length.")

    valid = np.isfinite(y) & np.isfinite(exp_arr) & np.isfinite(act_short) & np.isfinite(act_full)
    if time_of_day is not None:
        tod_raw = np.asarray(time_of_day)
        if len(tod_raw) != n:
            raise ValueError("`time_of_day` must have the same length as `is_low`.")
    else:
        tod_raw = None

    days_arr = days_arr[valid]
    y = (y[valid] > 0.5).astype(float)
    exp_arr = exp_arr[valid]
    act_short = np.maximum(act_short[valid], 0.0)
    act_full = np.maximum(act_full[valid], 0.0)
    if tod_raw is not None:
        tod_raw = tod_raw[valid]

    n_valid = len(y)
    if n_valid < 40:
        raise ValueError(f"Need at least 40 valid readings for context audit; got {n_valid}.")

    uniq_days = np.unique(days_arr)
    day_rows = [np.where(days_arr == d)[0] for d in uniq_days]
    n_days = len(uniq_days)

    q_cuts = np.quantile(exp_arr, [0.25, 0.50, 0.75])
    quart = np.digitize(exp_arr, q_cuts)

    # Pre-draw day-clustered bootstrap index sets so all CIs share the same resampling structure
    boot_indices = [
        np.concatenate([day_rows[int(d_idx)] for d_idx in gen.integers(0, n_days, size=n_days)])
        for _ in range(n_boot)
    ]

    def _rate_diff_ci(mask_hi: np.ndarray, mask_lo: np.ndarray) -> Tuple[float, List[float]]:
        if mask_hi.sum() == 0 or mask_lo.sum() == 0:
            return float("nan"), [float("nan"), float("nan")]
        obs = float(y[mask_hi].mean() - y[mask_lo].mean())
        diffs = []
        for ii in boot_indices:
            mh = mask_hi[ii]
            ml = mask_lo[ii]
            if mh.any() and ml.any():
                diffs.append(float(y[ii][mh].mean() - y[ii][ml].mean()))
        if not diffs:
            return obs, [float("nan"), float("nan")]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return obs, [float(lo), float(hi)]

    q_rates = [float(y[quart == k].mean()) if (quart == k).any() else float("nan") for k in range(4)]
    q_counts = [int((quart == k).sum()) for k in range(4)]
    overall_diff, overall_ci = _rate_diff_ci(quart == 3, quart == 0)

    strata_summary: List[Dict[str, object]] = []
    for lo_v, hi_v in activity_bins:
        in_bin = (act_full >= lo_v) & (act_full < hi_v)
        n_q1 = int((in_bin & (quart == 0)).sum())
        n_q4 = int((in_bin & (quart == 3)).sum())
        entry: Dict[str, object] = {
            "activity_lo": float(lo_v),
            "activity_hi": None if math.isinf(hi_v) else float(hi_v),
            "n_total": int(in_bin.sum()),
            "n_q1": n_q1,
            "n_q4": n_q4,
            "rate_q1": float(y[in_bin & (quart == 0)].mean()) if n_q1 > 0 else float("nan"),
            "rate_q4": float(y[in_bin & (quart == 3)].mean()) if n_q4 > 0 else float("nan"),
        }
        if n_q1 >= min_cell_n and n_q4 >= min_cell_n:
            diff_s, ci_s = _rate_diff_ci(in_bin & (quart == 3), in_bin & (quart == 0))
            entry["q4_minus_q1"] = diff_s
            entry["q4_minus_q1_ci"] = ci_s
        else:
            entry["q4_minus_q1"] = None
            entry["q4_minus_q1_ci"] = None
            entry["sparse_cell_omitted"] = True
        strata_summary.append(entry)

    # Sequential logistic regression models
    exp_scaled = (exp_arr - float(np.mean(exp_arr))) / float(exposure_unit)
    base_cols: List[np.ndarray] = [np.ones(n_valid, dtype=float), exp_scaled]
    if tod_raw is not None:
        levels = np.unique(tod_raw)
        if len(levels) > 1:
            tod_dummies = np.column_stack([(tod_raw == lv).astype(float) for lv in levels[1:]])
            base_cols.append(tod_dummies)

    X_base = np.column_stack(base_cols)
    X_short = np.column_stack([X_base, np.log1p(act_short)])
    X_full = np.column_stack([X_base, np.log1p(act_full)])

    designs = {
        "exposure_baseline": X_base,
        "plus_short_activity": X_short,
        "plus_full_activity": X_full,
    }
    point_beta = {name: float(_fit_logistic_beta(X, y)[1]) for name, X in designs.items()}
    boot_beta: Dict[str, List[float]] = {name: [] for name in designs}
    for ii in boot_indices:
        yi = y[ii]
        if yi.sum() == 0 or yi.sum() == len(yi):
            continue
        for name, X in designs.items():
            boot_beta[name].append(float(_fit_logistic_beta(X[ii], yi)[1]))

    models_out: Dict[str, Dict[str, object]] = {}
    base_b = point_beta["exposure_baseline"]
    boot_base = np.asarray(boot_beta["exposure_baseline"], dtype=float)
    for name in designs:
        b_arr = np.asarray(boot_beta[name], dtype=float)
        lo_b, hi_b = np.percentile(b_arr, [2.5, 97.5])
        m_info: Dict[str, object] = {
            "log_or_per_unit": point_beta[name],
            "or_per_unit": math.exp(point_beta[name]),
            "or_ci": [math.exp(float(lo_b)), math.exp(float(hi_b))],
        }
        if name != "exposure_baseline" and abs(base_b) > 1e-9:
            atten = 1.0 - point_beta[name] / base_b
            valid_b = np.abs(boot_base) > 1e-6
            if valid_b.any():
                shares = 1.0 - b_arr[valid_b] / boot_base[valid_b]
                a_lo, a_hi = np.percentile(shares, [2.5, 97.5])
                atten_ci = [float(a_lo), float(a_hi)]
            else:
                atten_ci = [float("nan"), float("nan")]
            m_info["share_of_log_or_removed"] = float(atten)
            m_info["share_removed_ci"] = atten_ci
        models_out[name] = m_info

    return {
        "n_readings": n_valid,
        "n_days": n_days,
        "exposure_unit": float(exposure_unit),
        "quartile_cuts": [float(c) for c in q_cuts],
        "low_rate_by_quartile": q_rates,
        "n_by_quartile": q_counts,
        "q4_minus_q1": overall_diff,
        "q4_minus_q1_ci": overall_ci,
        "by_activity_stratum": strata_summary,
        "logistic_models": models_out,
    }
