"""Synthetic consumer smartwatch data generator for reproducible testing and tutorials."""
from __future__ import annotations

from datetime import date, timedelta
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter


DEFAULT_METRICS = [
    ("steps", "activity"),
    ("exercise", "activity"),
    ("stand", "activity"),
    ("rhr", "cardiac"),
    ("walk_hr", "cardiac"),
    ("hrv_sdnn", "cardiac"),
    ("walk_speed", "gait"),
    ("step_len", "gait"),
    ("double_support", "gait"),
    ("ambient_noise", "audio"),
    ("headphone_db", "audio"),
    ("tmax", "weather"),
    ("humidity", "weather"),
]


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    burn = 50
    x = lfilter([1.0], [1.0, -phi], rng.standard_normal(n + burn))[burn:]
    return x / (np.std(x) + 1e-12)


def _smooth_walk(rng: np.random.Generator, n: int) -> np.ndarray:
    w = np.cumsum(rng.standard_normal(n))
    kernel = np.ones(60) / 60.0
    s = np.convolve(np.pad(w, 30, mode="edge"), kernel, mode="same")[30 : 30 + n]
    return (s - np.mean(s)) / (np.std(s) + 1e-12)


def simulate_wearable_record(
    n_days: int = 1460,
    metrics: Sequence[Tuple[str, str]] = DEFAULT_METRICS,
    planted_couplings: Optional[Dict[Tuple[str, str], float]] = None,
    slow_share: float = 0.35,
    fast_phi: float = 0.20,
    weekday_sd: float = 0.20,
    wear_rate: float = 0.70,
    seed: int = 20261201,
) -> Dict[str, object]:
    """Simulate a multi-year daily smartwatch record with drift, device jumps, missingness, and known true couplings.

    Contains zero personal data; safe to distribute and run in CI or tutorials.
    """
    rng = np.random.default_rng(seed)
    names = [m[0] for m in metrics]
    families = {m[0]: m[1] for m in metrics}
    m_count = len(names)

    if planted_couplings is None:
        planted_couplings = {
            ("steps", "exercise"): 0.65,
            ("walk_speed", "step_len"): 0.60,
            ("walk_speed", "exercise"): 0.30,    # definitional-like
            ("steps", "ambient_noise"): 0.35,    # contextual-like
            ("ambient_noise", "rhr"): 0.25,      # candidate cross-domain association
        }

    d0 = date(2022, 1, 1)
    dates = [d0 + timedelta(days=i) for i in range(n_days)]
    weekdays = np.array([d.weekday() for d in dates], dtype=int)
    t = np.arange(n_days)
    season = np.sin(2.0 * np.pi * t / 365.25 + rng.uniform(0.0, 2.0 * np.pi))
    n_jumps = max(1, int(rng.poisson(n_days / 900.0)))
    if n_days >= 90:
        lo_j = min(120, max(30, n_days // 4))
        hi_j = max(lo_j + 1, n_days - lo_j)
        jump_days = np.sort(rng.integers(lo_j, hi_j, size=n_jumps))
    else:
        jump_days = np.array([], dtype=int)

    fast = np.stack([_ar1(rng, n_days, fast_phi) for _ in range(m_count)], axis=1)
    for (src, dst), weight in planted_couplings.items():
        if src in names and dst in names:
            i, j = names.index(src), names.index(dst)
            w = max(-0.95, min(0.95, float(weight)))
            fast[:, j] = w * fast[:, i] + math.sqrt(1.0 - w * w) * fast[:, j]

    raw = np.empty((n_days, m_count), dtype=float)
    for j in range(m_count):
        slow = _smooth_walk(rng, n_days) + rng.normal(0.0, 1.0) * season
        for jd in jump_days:
            slow[jd:] += rng.normal(0.0, 1.0)
        slow = (slow - np.mean(slow)) / (np.std(slow) + 1e-12)
        wd_profile = rng.normal(0.0, 1.0, 7)
        wd_profile = (wd_profile - np.mean(wd_profile)) / (np.std(wd_profile) + 1e-12)
        fast_share = max(1.0 - slow_share - weekday_sd**2, 0.05)
        raw[:, j] = (
            math.sqrt(slow_share) * slow
            + weekday_sd * wd_profile[weekdays]
            + math.sqrt(fast_share) * fast[:, j]
        )

    wear = rng.random(n_days) < min(0.98, wear_rate / 0.88)
    for _ in range(rng.poisson(n_days / 180.0)):
        start = int(rng.integers(0, n_days))
        wear[start : start + int(rng.integers(3, 14))] = False
    for j, name in enumerate(names):
        if families[name] == "weather":
            continue
        keep = wear & (rng.random(n_days) < 0.96)
        raw[~keep, j] = np.nan

    return dict(
        raw=raw,
        dates=dates,
        weekdays=weekdays,
        metric_names=names,
        families=families,
        planted_couplings=dict(planted_couplings),
        device_jump_days=jump_days.tolist(),
    )
