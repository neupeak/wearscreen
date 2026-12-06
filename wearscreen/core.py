"""Core statistical routines of wearscreen."""
from __future__ import annotations

import collections
import itertools
import math
from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata, t as tdist


def rolling_zscore(
    x: np.ndarray,
    window: int = 30,
    min_prior: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize each daily value against the preceding `window` calendar days.

    Returns (z, deviation_from_baseline, baseline_mean), with NaN where fewer than
    `min_prior` valid observations exist in `[i - window, i)` or prior SD is zero.
    """
    x = np.asarray(x, dtype=float)
    v = np.nan_to_num(x)
    c = (~np.isnan(x)).astype(float)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    cq = np.concatenate([[0.0], np.cumsum(v * v)])
    cc = np.concatenate([[0.0], np.cumsum(c)])
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - window)
    n = cc[idx] - cc[lo]
    s = cs[idx] - cs[lo]
    q = cq[idx] - cq[lo]
    with np.errstate(all="ignore"):
        mean = s / n
        sd = np.sqrt(np.maximum(q / n - mean * mean, 0.0))
        z = (x - mean) / sd
        dev = x - mean
    invalid = (n < min_prior) | ~(sd > 1e-9) | np.isnan(x)
    z[invalid] = np.nan
    dev[invalid] = np.nan
    mean[invalid] = np.nan
    return z, dev, mean


def _residualize(y: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    if covariates.size == 0:
        return y - np.mean(y)
    design = np.column_stack([np.ones(len(y)), covariates])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def rank_partial_corr(
    x: np.ndarray,
    y: np.ndarray,
    covariates: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Rank-transform `x` and `y`, residualize on `covariates` (entered unranked), and return (rho, ex, ey)."""
    rx = rankdata(x)
    ry = rankdata(y)
    if covariates is None or covariates.size == 0:
        ex = rx - np.mean(rx)
        ey = ry - np.mean(ry)
    else:
        cov = np.asarray(covariates, dtype=float)
        if cov.ndim == 1:
            cov = cov[:, None]
        design = np.column_stack([np.ones(len(x)), cov])
        xy = np.column_stack([rx, ry])
        beta, *_ = np.linalg.lstsq(design, xy, rcond=None)
        res = xy - design @ beta
        ex, ey = res[:, 0], res[:, 1]
    denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
    r = float(np.dot(ex, ey) / denom) if denom > 0 else 0.0
    return r, ex, ey


def circular_shift_p(
    ex: np.ndarray,
    ey: np.ndarray,
    min_shift: int = 30,
    n_perm: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Two-sided p-value against an autocorrelation-preserving circular-shift null.

    If `n_perm` is None (default), evaluates every admissible shift in `[min_shift, n - min_shift]`
    exactly in O(n log n) via FFT cross-correlation. Otherwise draws `n_perm` random shifts.
    """
    a = np.asarray(ex, dtype=float) - np.mean(ex)
    b = np.asarray(ey, dtype=float) - np.mean(ey)
    n = len(a)
    ms = min(min_shift, max(1, n // 6))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0 or n <= 2 * ms + 1:
        return 1.0
    r0 = float(np.dot(a, b) / denom)
    if n_perm is None:
        cc = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), n) / denom
        null = cc[ms : n - ms + 1]
        return (int(np.sum(np.abs(null) >= abs(r0) - 1e-12)) + 1) / (len(null) + 1)
    gen = np.random.default_rng() if rng is None else rng
    shifts = gen.integers(ms, n - ms, n_perm)
    null = np.array([np.dot(np.roll(a, int(s)), b) / denom for s in shifts])
    return (int(np.sum(np.abs(null) >= abs(r0) - 1e-12)) + 1) / (n_perm + 1)


def phase_surrogate_p(
    ex: np.ndarray,
    ey: np.ndarray,
    n_surrogates: int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Two-sided p-value using phase-randomized Fourier surrogates (no resolution floor tied to n)."""
    gen = np.random.default_rng() if rng is None else rng
    a = np.asarray(ex, dtype=float) - np.mean(ex)
    b = np.asarray(ey, dtype=float) - np.mean(ey)
    n = len(a)
    b_unit = b / (np.linalg.norm(b) + 1e-12)
    r0 = float(np.dot(a, b_unit) / (np.linalg.norm(a) + 1e-12))
    amp = np.abs(np.fft.rfft(a))
    hits = 0
    chunk = min(1000, n_surrogates)
    done = 0
    while done < n_surrogates:
        m = min(chunk, n_surrogates - done)
        ph = gen.uniform(0.0, 2.0 * np.pi, (m, len(amp)))
        ph[:, 0] = 0.0
        if n % 2 == 0:
            ph[:, -1] = 0.0
        sur = np.fft.irfft(amp * np.exp(1j * ph), n, axis=1)
        sur -= sur.mean(axis=1, keepdims=True)
        cors = (sur @ b_unit) / (np.linalg.norm(sur, axis=1) + 1e-12)
        hits += int(np.sum(np.abs(cors) >= abs(r0) - 1e-12))
        done += m
    return (hits + 1) / (n_surrogates + 1)


def benjamini_hochberg(p_values: Sequence[float], q: float = 0.05, arbitrary_dependence: bool = False) -> np.ndarray:
    """Benjamini-Hochberg (or Benjamini-Yekutieli if `arbitrary_dependence=True`) step-up filter."""
    pv = np.asarray(p_values, dtype=float)
    m = len(pv)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(pv)
    c = float(np.sum(1.0 / np.arange(1, m + 1))) if arbitrary_dependence else 1.0
    passed = np.zeros(m, dtype=bool)
    valid = [k for k in range(m) if pv[order[k]] <= (k + 1) / m * q / c]
    if valid:
        passed[order[: max(valid) + 1]] = True
    return passed


def _weekday_dummies(weekdays: np.ndarray) -> np.ndarray:
    return np.stack([(weekdays == k).astype(float) for k in range(6)], axis=1)


def screen_within_person(
    raw_matrix: np.ndarray,
    metric_names: Sequence[str],
    weekdays: np.ndarray,
    families: Optional[Dict[str, str]] = None,
    steps_metric: Optional[str] = "steps",
    definitional_rules: Optional[Sequence[Tuple[Iterable[str], Iterable[str]]]] = None,
    contextual_rules: Optional[Sequence[Tuple[Iterable[str], Iterable[str]]]] = None,
    window: int = 30,
    min_prior: int = 7,
    min_overlap: int = 300,
    min_shift: int = 30,
    n_perm: Optional[int] = None,
    fdr_q: float = 0.05,
    min_rho: float = 0.10,
    min_half_rho: float = 0.05,
    null_method: str = "circular_shift",
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Run the full within-person pairwise screen (same-day and next-day lags) on one participant's daily matrix."""
    raw = np.asarray(raw_matrix, dtype=float)
    n_days, n_metrics = raw.shape
    names = list(metric_names)
    fams = {m: m for m in names} if families is None else dict(families)
    def_rules = [(set(a), set(b)) for a, b in (definitional_rules or [])]
    ctx_rules = [(set(a), set(b)) for a, b in (contextual_rules or [])]

    Z = np.empty_like(raw)
    DEV = np.empty_like(raw)
    for j in range(n_metrics):
        Z[:, j], DEV[:, j], _ = rolling_zscore(raw[:, j], window=window, min_prior=min_prior)

    WD = _weekday_dummies(np.asarray(weekdays, dtype=int))
    steps_idx = names.index(steps_metric) if (steps_metric and steps_metric in names) else None

    def classify_pair(a: str, b: str) -> str:
        if fams.get(a) == fams.get(b):
            return "same_domain"
        pair = {a, b}
        for sa, sb in def_rules:
            if (pair & sa) and (pair & sb):
                return "definitional"
        for sa, sb in ctx_rules:
            if (pair & sa) and (pair & sb):
                return "contextual"
        return "candidate"

    tests: List[Dict[str, object]] = []
    for ia, ib in itertools.permutations(range(n_metrics), 2):
        for lag in (0, 1):
            if lag == 0 and ia > ib:
                continue
            a, b = names[ia], names[ib]
            xa = Z[: n_days - lag, ia]
            yb = Z[lag:, ib]
            ctrls = [WD[lag:]]
            if steps_idx is not None and steps_idx not in (ia, ib):
                ctrls.append(Z[lag:, steps_idx : steps_idx + 1])
            if lag == 1:
                ctrls.append(Z[: n_days - 1, ib : ib + 1])
            C = np.column_stack(ctrls)
            ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(axis=1)
            n = int(ok.sum())
            if n < min_overlap:
                continue
            r, ex, ey = rank_partial_corr(xa[ok], yb[ok], C[ok])
            if null_method == "circular_shift":
                p = circular_shift_p(ex, ey, min_shift=min_shift, n_perm=n_perm, rng=rng)
            elif null_method == "phase_surrogate":
                p = phase_surrogate_p(ex, ey, rng=rng)
            elif null_method == "parametric_t":
                k_cov = C.shape[1]
                tt = r * math.sqrt((n - 2 - k_cov) / max(1.0 - r * r, 1e-12))
                p = float(2.0 * tdist.sf(abs(tt), n - 2 - k_cov))
            else:
                raise ValueError(f"Unknown null_method: {null_method}")

            h = n // 2
            r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
            r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
            xs = xa[ok]
            dv = DEV[lag:, ib][ok]
            q1, q3 = np.quantile(xs, [0.25, 0.75])
            eff_dev = float(np.nanmean(dv[xs >= q3]) - np.nanmean(dv[xs <= q1]))
            tests.append(
                dict(
                    x=a,
                    y=b,
                    lag=lag,
                    n_days=n,
                    rho=r,
                    p=p,
                    rho_half1=r1,
                    rho_half2=r2,
                    effect_q4_minus_q1=eff_dev,
                    category=classify_pair(a, b),
                )
            )

    fdr_flags = benjamini_hochberg([float(t["p"]) for t in tests], q=fdr_q)
    for t, passed in zip(tests, fdr_flags):
        t["pass_fdr"] = bool(passed)
        t["survived"] = bool(
            passed
            and abs(float(t["rho"])) >= min_rho
            and np.sign(float(t["rho_half1"])) == np.sign(float(t["rho_half2"]))
            and min(abs(float(t["rho_half1"])), abs(float(t["rho_half2"]))) >= min_half_rho
        )

    survivors = [t for t in tests if t["survived"]]
    return dict(
        n_tests=len(tests),
        n_pass_fdr=int(fdr_flags.sum()),
        n_survived=len(survivors),
        by_category=dict(collections.Counter(str(t["category"]) for t in survivors)),
        survivors=survivors,
        all_tests=tests,
    )


def screen_pooled(
    records: Sequence[Tuple[np.ndarray, np.ndarray]],
    metric_names: Sequence[str],
    families: Optional[Dict[str, str]] = None,
    steps_metric: Optional[str] = "steps",
    definitional_rules: Optional[Sequence[Tuple[Iterable[str], Iterable[str]]]] = None,
    contextual_rules: Optional[Sequence[Tuple[Iterable[str], Iterable[str]]]] = None,
    min_days: int = 40,
    min_participants: int = 5,
    n_perm: int = 2000,
    min_shift: int = 7,
    fdr_q: float = 0.05,
    min_rho: float = 0.10,
    min_half_rho: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, object]:
    """Pooled circular-shift screen across multiple short-duration participant records `(raw_matrix, weekdays)`."""
    gen = np.random.default_rng() if rng is None else rng
    names = list(metric_names)
    fams = {m: m for m in names} if families is None else dict(families)
    def_rules = [(set(a), set(b)) for a, b in (definitional_rules or [])]
    ctx_rules = [(set(a), set(b)) for a, b in (contextual_rules or [])]
    steps_idx = names.index(steps_metric) if (steps_metric and steps_metric in names) else None

    z_records = []
    for raw, wd in records:
        raw = np.asarray(raw, dtype=float)
        Z = np.stack([rolling_zscore(raw[:, j])[0] for j in range(raw.shape[1])], axis=1)
        z_records.append((Z, _weekday_dummies(np.asarray(wd, dtype=int))))

    def classify_pair(a: str, b: str) -> str:
        if fams.get(a) == fams.get(b):
            return "same_domain"
        pair = {a, b}
        for sa, sb in def_rules:
            if (pair & sa) and (pair & sb):
                return "definitional"
        for sa, sb in ctx_rules:
            if (pair & sa) and (pair & sb):
                return "contextual"
        return "candidate"

    tests: List[Dict[str, object]] = []
    for ia, ib in itertools.permutations(range(len(names)), 2):
        for lag in (0, 1):
            if lag == 0 and ia > ib:
                continue
            units = []
            for Z, WD in z_records:
                n = len(Z)
                xa, yb = Z[: n - lag, ia], Z[lag:, ib]
                ctrls = [WD[lag:]]
                if steps_idx is not None and steps_idx not in (ia, ib):
                    ctrls.append(Z[lag:, steps_idx : steps_idx + 1])
                if lag == 1:
                    ctrls.append(Z[: n - 1, ib : ib + 1])
                C = np.column_stack(ctrls)
                ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(axis=1)
                m = int(ok.sum())
                if m < min_days or np.std(xa[ok]) == 0 or np.std(yb[ok]) == 0:
                    continue
                r, ex, ey = rank_partial_corr(xa[ok], yb[ok], C[ok])
                if not np.isfinite(r):
                    continue
                denom = float(np.linalg.norm(ex) * np.linalg.norm(ey))
                cc = np.fft.irfft(np.conj(np.fft.rfft(ex)) * np.fft.rfft(ey), m) / denom
                h = m // 2
                r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
                r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
                units.append(dict(n=m, k=C.shape[1], r=r, cc=cc, r1=r1, r2=r2))
            if len(units) < min_participants:
                continue
            w = np.array([max(u["n"] - 3 - u["k"], 1) for u in units], dtype=float)
            zs = np.arctanh(np.clip([u["r"] for u in units], -0.999, 0.999))
            obs = float(np.sum(w * zs) / np.sum(w))
            null = np.zeros(n_perm)
            for u, wi in zip(units, w):
                m = int(u["n"])
                ms = max(min_shift, m // 10)
                sh = gen.integers(ms, m - ms + 1, n_perm)
                null += wi * np.arctanh(np.clip(u["cc"][sh], -0.999, 0.999))
            null /= np.sum(w)
            p = (int(np.sum(np.abs(null) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1)
            h1 = float(np.tanh(np.sum(w * np.arctanh(np.clip([u["r1"] for u in units], -0.999, 0.999))) / np.sum(w)))
            h2 = float(np.tanh(np.sum(w * np.arctanh(np.clip([u["r2"] for u in units], -0.999, 0.999))) / np.sum(w)))
            tests.append(
                dict(
                    x=names[ia],
                    y=names[ib],
                    lag=lag,
                    k_participants=len(units),
                    n_days=int(sum(u["n"] for u in units)),
                    rho=float(np.tanh(obs)),
                    p=p,
                    rho_half1=h1,
                    rho_half2=h2,
                    category=classify_pair(names[ia], names[ib]),
                )
            )

    fdr_flags = benjamini_hochberg([float(t["p"]) for t in tests], q=fdr_q)
    for t, passed in zip(tests, fdr_flags):
        t["pass_fdr"] = bool(passed)
        t["survived"] = bool(
            passed
            and abs(float(t["rho"])) >= min_rho
            and np.sign(float(t["rho_half1"])) == np.sign(float(t["rho_half2"]))
            and min(abs(float(t["rho_half1"])), abs(float(t["rho_half2"]))) >= min_half_rho
        )
    survivors = [t for t in tests if t["survived"]]
    return dict(
        n_tests=len(tests),
        n_pass_fdr=int(fdr_flags.sum()),
        n_survived=len(survivors),
        survivors=survivors,
        all_tests=tests,
    )


def monthly_shift_screen(
    dates: Sequence[date],
    values: Sequence[float],
    min_days_per_month: int = 10,
    lookback_months: int = 6,
    min_prior_months: int = 4,
    z_threshold: float = 3.0,
) -> List[Dict[str, object]]:
    """Detect sustained monthly shifts invisible to 30-day rolling standardization."""
    by_month: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
    for d, v in zip(dates, values):
        if v is not None and not np.isnan(v):
            by_month[(d.year, d.month)].append(float(v))
    months = sorted(m for m, vals in by_month.items() if len(vals) >= min_days_per_month)
    events: List[Dict[str, object]] = []
    for i, mm in enumerate(months):
        prev = [float(np.median(by_month[p])) for p in months[max(0, i - lookback_months) : i]]
        if len(prev) < min_prior_months:
            continue
        med = float(np.median(prev))
        mad = float(np.median(np.abs(np.array(prev) - med))) * 1.4826
        cur = float(np.median(by_month[mm]))
        scale = max(mad, abs(med) * 0.02, 1e-6)
        rz = (cur - med) / scale
        if abs(rz) >= z_threshold:
            events.append(
                dict(
                    month=f"{mm[0]:04d}-{mm[1]:02d}",
                    value=cur,
                    prior_median=med,
                    robust_z=rz,
                    pct_change=100.0 * (cur / med - 1.0) if med != 0 else np.nan,
                )
            )
    return events
