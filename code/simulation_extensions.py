"""Targeted statistical simulation extensions addressing key methodological reviewer questions:
  1. Comparison against multi-participant Linear Mixed-Effects Models (LMM) with/without AR(1)
     residuals and single-person nonparametric spline/LOESS (GAM-style) detrending.
  2. Informative missingness (MNAR) stress tests (outcome-driven, exposure-driven, and joint
     collider non-wear) evaluating Type I error, power, and attenuation bias.
  3. Rolling baseline window sensitivity sweep (W = 7, 14, 30, 60, 90 days) and non-Gaussian
     heavy-tailed (Student-t3) / right-skewed (log-normal) innovation stress tests.

Usage:
    python3 code/simulation_extensions.py output
Writes output/simulation_extensions.json (fixed seed; does not modify existing simulation.json).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings

import numpy as np
from scipy.interpolate import BSpline
from scipy.signal import lfilter
from scipy.stats import norm, rankdata, t as tdist

warnings.filterwarnings('ignore', category=RuntimeWarning)

SEED = 20261218
SCENARIOS = {
    'S0_white':           dict(slow=0.0,  phi=0.0, wd=0.0, shared=False, conf=0.0),
    'S1_autocorrelated':  dict(slow=0.0,  phi=0.5, wd=0.0, shared=False, conf=0.0),
    'S2_drift_devices':   dict(slow=0.35, phi=0.2, wd=0.2, shared=True,  conf=0.0),
    'S3_plus_confounder': dict(slow=0.35, phi=0.2, wd=0.2, shared=True,  conf=0.4),
}


def resid(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_rank(x, y, C):
    ex, ey = resid(rankdata(x), C), resid(rankdata(y), C)
    return float(np.corrcoef(ex, ey)[0, 1]), ex, ey


def shift_p(ex, ey, min_shift=30):
    n = len(ex)
    ms = min(min_shift, max(5, n // 6))
    r = float(np.corrcoef(ex, ey)[0, 1])
    cc = np.fft.irfft(np.conj(np.fft.rfft(ex)) * np.fft.rfft(ey), n) / (np.linalg.norm(ex) * np.linalg.norm(ey))
    null = cc[ms:n - ms + 1]
    return (int(np.sum(np.abs(null) >= abs(r) - 1e-12)) + 1) / (len(null) + 1)


def zscore_w(x, window=30, min_prior=7):
    v = np.nan_to_num(x)
    c = (~np.isnan(x)).astype(float)
    cs = np.concatenate([[0], np.cumsum(v)])
    cq = np.concatenate([[0], np.cumsum(v * v)])
    cc = np.concatenate([[0], np.cumsum(c)])
    i = np.arange(len(x))
    lo = np.maximum(0, i - window)
    n = cc[i] - cc[lo]
    s = cs[i] - cs[lo]
    q = cq[i] - cq[lo]
    with np.errstate(all='ignore'):
        m = s / n
        sd = np.sqrt(np.maximum(q / n - m * m, 0))
        z = (x - m) / sd
    z[(n < min_prior) | ~(sd > 1e-9) | np.isnan(x)] = np.nan
    return z


def wd_dummies(wd):
    return np.stack([(wd == k).astype(float) for k in range(6)], 1)


def ar1_innov(rng, n, phi, dist='normal'):
    burn = 50
    if dist == 'normal':
        eps = rng.standard_normal(n + burn)
    elif dist == 't3':
        eps = rng.standard_t(df=3, size=n + burn) / math.sqrt(3.0)
    elif dist == 'lognormal':
        raw = np.exp(0.7 * rng.standard_normal(n + burn))
        eps = (raw - raw.mean()) / (raw.std() + 1e-12)
    else:
        raise ValueError(dist)
    x = lfilter([1.0], [1.0, -phi], eps)[burn:]
    return (x - x.mean()) / (x.std() + 1e-12)


def smooth_walk(rng, n):
    w = np.cumsum(rng.standard_normal(n))
    k = np.ones(60) / 60
    s = np.convolve(np.pad(w, 30, mode='edge'), k, mode='same')[30:30 + n]
    return (s - s.mean()) / (s.std() + 1e-12)


def gen_person(rng, n, n_metrics, sc, present=0.54, couple=None, conf_targets=(), dist='normal', mnar='none'):
    t = np.arange(n)
    wd = (t + int(rng.integers(7))) % 7
    season = np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi))
    k_dev = max(1, rng.poisson(n / 1100)) if sc['shared'] else 0
    dev_at = np.sort(rng.integers(0, n, k_dev))
    fast = np.stack([ar1_innov(rng, n, sc['phi'], dist=dist) for _ in range(n_metrics)], 1)
    for j in conf_targets:
        fast[:, j] = sc['conf'] * fast[:, 0] + math.sqrt(1 - sc['conf'] ** 2) * fast[:, j]
    for (i, j), b in (couple or {}).items():
        fast[:, j] = b * fast[:, i] + math.sqrt(1 - b * b) * fast[:, j]
    X_full = np.empty((n, n_metrics))
    for j in range(n_metrics):
        slow = smooth_walk(rng, n)
        if sc['shared']:
            slow = slow + rng.normal(0, 1) * season
            for a in dev_at:
                slow[a:] += rng.normal(0, 1.0)
            slow = (slow - slow.mean()) / (slow.std() + 1e-12)
        wdeff = rng.normal(0, 1, 7)
        wdeff = (wdeff - wdeff.mean()) / (wdeff.std() + 1e-12)
        fs = 1 - sc['slow'] - sc['wd'] ** 2
        val = math.sqrt(sc['slow']) * slow + sc['wd'] * wdeff[wd] + math.sqrt(max(fs, 0.05)) * fast[:, j]
        if dist == 'lognormal':
            # Right-skew positive physiological/step scale while preserving rank structure
            val = np.exp(0.55 * val)
        X_full[:, j] = val

    # Base MCAR wear mask + multi-day non-wear gaps
    p_base = min(0.95, present / 0.88)
    wear = rng.random(n) < p_base
    for _ in range(rng.poisson(n / 180)):
        a = int(rng.integers(n))
        wear[a:a + int(rng.integers(3, 15))] = False

    # Informative MNAR dropout overlays (keeps overall wear near typical ~50-55% by adjusting base)
    if mnar != 'none':
        # Metric 1 = X, Metric 2 = Y; standardize fast components for threshold
        fx = (fast[:, 1] - fast[:, 1].mean()) / (fast[:, 1].std() + 1e-12)
        fy = (fast[:, 2] - fast[:, 2].mean()) / (fast[:, 2].std() + 1e-12)
        if mnar == 'outcome_tail':
            # Sick/stressed days (low Y tail, e.g. low HRV) have much higher non-wear probability
            p_keep = 1.0 / (1.0 + np.exp(-(1.2 + 1.2 * fy)))  # ~77% at fy=0, ~31% at fy=-1.67
            wear = wear & (rng.random(n) < p_keep)
        elif mnar == 'exposure_tail':
            # High exposure days have higher non-wear probability
            p_keep = 1.0 / (1.0 + np.exp(-(1.2 - 1.2 * fx)))
            wear = wear & (rng.random(n) < p_keep)
        elif mnar == 'joint_collider':
            # Classic collider: wear drops when BOTH exposure and outcome deviate together (fx + fy high)
            s = (fx + fy) / math.sqrt(2.0)
            p_keep = 1.0 / (1.0 + np.exp(-(1.2 - 1.2 * s)))
            wear = wear & (rng.random(n) < p_keep)

    X = X_full.copy()
    for j in range(n_metrics):
        X[~(wear & (rng.random(n) < 0.97)), j] = np.nan
    return X, wd


def bspline_basis(t_norm, n_basis=12):
    """Natural cubic B-spline basis (GAM-like smooth time term, ~2-month knots on 2-year data)."""
    degree = 3
    n_int = max(1, n_basis - degree - 1)
    knots = np.concatenate([
        np.zeros(degree + 1),
        np.linspace(0, 1, n_int + 2)[1:-1],
        np.ones(degree + 1),
    ])
    B = np.column_stack([
        BSpline.basis_element(knots[i:i + degree + 2], extrapolate=True)(t_norm)
        for i in range(len(knots) - degree - 1)
    ])
    # Drop last column to avoid collinearity with intercept
    return B[:, :-1]


def spline_gam_p(x, y, steps, wd, t_idx, n_total, n_basis=12):
    """Nonparametric cubic-spline (GAM-style) detrending + covariates + parametric t-test."""
    ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(steps)
    m = int(ok.sum())
    if m < 40:
        return 1.0, 0.0
    t_norm = t_idx[ok] / max(1, n_total - 1)
    B = bspline_basis(t_norm, n_basis=n_basis)
    C = np.column_stack([B, wd_dummies(wd[ok]), rankdata(steps[ok])])
    r, _, _ = partial_rank(x[ok], y[ok], C)
    df = m - 2 - C.shape[1]
    if df <= 2 or abs(r) >= 0.9999:
        return 1.0, r
    tstat = r * math.sqrt(df / max(1e-12, 1.0 - r * r))
    return float(2.0 * tdist.sf(abs(tstat), df)), r


def gls_ar1_single_p(x, y, steps, wd):
    """Single-person Feasible GLS with AR(1) residuals (Prais-Winsten on consecutive observed days)."""
    ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(steps)
    idx = np.where(ok)[0]
    m = len(idx)
    if m < 40:
        return 1.0, 0.0
    X = np.column_stack([np.ones(m), x[ok], steps[ok], wd_dummies(wd[ok])])
    Y = y[ok]
    beta0, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ beta0
    # Estimate AR(1) phi from consecutive calendar days
    consec = (np.diff(idx) == 1)
    if consec.sum() >= 15:
        phi = float(np.clip(np.corrcoef(e[:-1][consec], e[1:][consec])[0, 1], -0.95, 0.95))
    else:
        phi = 0.0
    # Transform consecutive pairs via Prais-Winsten quasi-differencing; keep gap starts scaled by sqrt(1-phi^2)
    Xt = np.empty_like(X)
    Yt = np.empty_like(Y)
    s0 = math.sqrt(max(1e-6, 1.0 - phi * phi))
    Xt[0], Yt[0] = s0 * X[0], s0 * Y[0]
    for k in range(1, m):
        gap = idx[k] - idx[k - 1]
        if gap == 1:
            Xt[k] = X[k] - phi * X[k - 1]
            Yt[k] = Y[k] - phi * Y[k - 1]
        else:
            p_g = phi ** gap
            sc_g = math.sqrt(max(1e-6, 1.0 - p_g * p_g))
            Xt[k] = (X[k] - p_g * X[k - 1]) / sc_g * s0
            Yt[k] = (Y[k] - p_g * Y[k - 1]) / sc_g * s0
    beta, *_ = np.linalg.lstsq(Xt, Yt, rcond=None)
    res = Yt - Xt @ beta
    df = m - Xt.shape[1]
    s2 = float(np.dot(res, res) / max(1, df))
    cov = s2 * np.linalg.pinv(Xt.T @ Xt)
    se = math.sqrt(max(1e-12, cov[1, 1]))
    tstat = beta[1] / se
    return float(2.0 * tdist.sf(abs(tstat), df)), float(beta[1])


def lmm_panel_test(panel_data, use_ar1=False, use_30d_z=False):
    """Multi-participant Linear Mixed-Effects Model (within-person fixed effects / random-intercept LMM)
    with optional within-person AR(1) GLS whitening and optional 30-day rolling standardization.
    Returns (two-sided p-value, pooled slope/estimate).
    """
    # Exact within-person demeaning (person fixed/random intercept absorbed; matches LMM when X is person-centered)
    # Plus optional Prais-Winsten AR(1) GLS per participant, with cluster-robust & model-based inference.
    Xs, Ys = [], []
    per_slopes = []
    per_vars = []
    for Xraw, wd in panel_data:
        if use_30d_z:
            x = zscore_w(Xraw[:, 1], 30, 7)
            y = zscore_w(Xraw[:, 2], 30, 7)
            st = zscore_w(Xraw[:, 0], 30, 7)
        else:
            x, y, st = Xraw[:, 1], Xraw[:, 2], Xraw[:, 0]
        ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(st)
        idx = np.where(ok)[0]
        m = len(idx)
        if m < 30:
            continue
        # Person-center (equivalent to random-intercept LMM within-person slope for balanced/large-n panels)
        xp = (x[ok] - np.mean(x[ok])) / (np.std(x[ok]) + 1e-12)
        yp = (y[ok] - np.mean(y[ok])) / (np.std(y[ok]) + 1e-12)
        stp = (st[ok] - np.mean(st[ok])) / (np.std(st[ok]) + 1e-12)
        Dm = wd_dummies(wd[ok])
        Dm = Dm - Dm.mean(0, keepdims=True)
        Xp = np.column_stack([xp, stp, Dm])
        if use_ar1:
            b0, *_ = np.linalg.lstsq(Xp, yp, rcond=None)
            e = yp - Xp @ b0
            consec = (np.diff(idx) == 1)
            phi = float(np.clip(np.corrcoef(e[:-1][consec], e[1:][consec])[0, 1], -0.95, 0.95)) if consec.sum() >= 15 else 0.0
            Xt = np.empty_like(Xp)
            Yt = np.empty_like(yp)
            s0 = math.sqrt(max(1e-6, 1.0 - phi * phi))
            Xt[0], Yt[0] = s0 * Xp[0], s0 * yp[0]
            for k in range(1, m):
                gap = idx[k] - idx[k - 1]
                if gap == 1:
                    Xt[k] = Xp[k] - phi * Xp[k - 1]
                    Yt[k] = yp[k] - phi * yp[k - 1]
                else:
                    p_g = phi ** gap
                    sc_g = math.sqrt(max(1e-6, 1.0 - p_g * p_g))
                    Xt[k] = (Xp[k] - p_g * Xp[k - 1]) / sc_g * s0
                    Yt[k] = (yp[k] - p_g * yp[k - 1]) / sc_g * s0
            Xp, yp = Xt, Yt
        Xs.append(Xp)
        Ys.append(yp)
        # Also collect per-person slope for random-slope cluster check
        bp, *_ = np.linalg.lstsq(Xp, yp, rcond=None)
        ep = yp - Xp @ bp
        dfp = max(1, m - Xp.shape[1] - 1)
        s2p = float(np.dot(ep, ep) / dfp)
        covp = s2p * np.linalg.pinv(Xp.T @ Xp)
        per_slopes.append(float(bp[0]))
        per_vars.append(float(max(1e-12, covp[0, 0])))

    if len(Xs) < 3:
        return 1.0, 1.0, 0.0
    Xall = np.vstack(Xs)
    Yall = np.concatenate(Ys)
    beta, *_ = np.linalg.lstsq(Xall, Yall, rcond=None)
    res = Yall - Xall @ beta
    df = max(1, len(Yall) - Xall.shape[1] - len(Xs))
    s2 = float(np.dot(res, res) / df)
    cov_mb = s2 * np.linalg.pinv(Xall.T @ Xall)
    # 1) Model-based LMM p-value (standard random-intercept LMM output in lme4/statsmodels)
    p_mb = float(2.0 * tdist.sf(abs(beta[0] / math.sqrt(max(1e-12, cov_mb[0, 0]))), df))
    # 2) Random-slope DerSimonian-Laird / cluster t-test across participants (k-1 df)
    ps = np.array(per_slopes)
    se_cl = float(np.std(ps, ddof=1) / math.sqrt(len(ps)))
    p_rs = float(2.0 * tdist.sf(abs(np.mean(ps) / max(1e-12, se_cl)), len(ps) - 1))
    return p_mb, p_rs, float(beta[0])


def wearscreen_panel_test(rng, panel_data, n_perm=500):
    """Exact pooled circular-shift wearscreen test across a multi-participant panel."""
    units = []
    for Xraw, wd in panel_data:
        z0 = zscore_w(Xraw[:, 0], 30, 7)
        z1 = zscore_w(Xraw[:, 1], 30, 7)
        z2 = zscore_w(Xraw[:, 2], 30, 7)
        C = np.column_stack([wd_dummies(wd), z0])
        ok = ~np.isnan(z1) & ~np.isnan(z2) & ~np.isnan(C).any(1)
        m = int(ok.sum())
        if m < 40:
            continue
        r, ex, ey = partial_rank(z1[ok], z2[ok], C[ok])
        if not np.isfinite(r):
            continue
        cc = np.fft.irfft(np.conj(np.fft.rfft(ex)) * np.fft.rfft(ey), m) / (np.linalg.norm(ex) * np.linalg.norm(ey))
        units.append((m, C.shape[1], r, cc))
    if len(units) < 3:
        return 1.0, 0.0
    w = np.array([u[0] - 3 - u[1] for u in units], float)
    zs = np.arctanh(np.clip([u[2] for u in units], -0.999, 0.999))
    obs = float(np.sum(w * zs) / np.sum(w))
    null = np.zeros(n_perm)
    for (m, _, _, cc), wi in zip(units, w):
        ms = max(7, m // 10)
        sh = rng.integers(ms, m - ms + 1, n_perm)
        null += wi * np.arctanh(np.clip(cc[sh], -0.999, 0.999))
    null /= np.sum(w)
    p = (int(np.sum(np.abs(null) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1)
    return float(p), float(np.tanh(obs))


def run_single_person_wearscreen(Xraw, wd, window=30, min_prior=7):
    z0 = zscore_w(Xraw[:, 0], window, min_prior)
    z1 = zscore_w(Xraw[:, 1], window, min_prior)
    z2 = zscore_w(Xraw[:, 2], window, min_prior)
    C = np.column_stack([wd_dummies(wd), z0])
    ok = ~np.isnan(z1) & ~np.isnan(z2) & ~np.isnan(C).any(1)
    m = int(ok.sum())
    if m < 40:
        return None, None, m
    r, ex, ey = partial_rank(z1[ok], z2[ok], C[ok])
    p = shift_p(ex, ey, min_shift=min(30, max(7, m // 10)))
    return p, r, m


def main(outdir: str):
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    out = dict(seed=SEED)

    # =========================================================================
    # EXTENSION 1A: Single-person GAM/Spline detrending & GLS-AR(1) vs wearscreen
    # (500 reps x 730 days across all 4 regimes S0-S3)
    # =========================================================================
    print('Running Extension 1A: Single-person GAM-spline & GLS-AR(1) vs wearscreen...')
    N_REP_1A = 500
    ext1a = {}
    t_idx = np.arange(730)
    for sname, sc in SCENARIOS.items():
        conf_t = (1, 2) if sc['conf'] > 0 else ()
        fp = dict(gls_ar1=0, spline_gam=0, wearscreen=0)
        n_valid = 0
        for _ in range(N_REP_1A):
            X, wd = gen_person(rng, 730, 3, sc, present=0.54, conf_targets=conf_t)
            p_ws, _, _ = run_single_person_wearscreen(X, wd, 30, 7)
            if p_ws is None:
                continue
            p_gls, _ = gls_ar1_single_p(X[:, 1], X[:, 2], X[:, 0], wd)
            p_gam, _ = spline_gam_p(X[:, 1], X[:, 2], X[:, 0], wd, t_idx, 730, n_basis=12)
            fp['gls_ar1'] += int(p_gls < 0.05)
            fp['spline_gam'] += int(p_gam < 0.05)
            fp['wearscreen'] += int(p_ws < 0.05)
            n_valid += 1
        ext1a[sname] = {k: round(v / n_valid, 4) for k, v in fp.items()}
        ext1a[sname]['n_reps'] = n_valid
        print(f"  {sname:20s}: GLS-AR(1)={ext1a[sname]['gls_ar1']:.3f} | GAM-spline={ext1a[sname]['spline_gam']:.3f} | wearscreen={ext1a[sname]['wearscreen']:.3f}")
    out['ext1a_single_person_baselines'] = ext1a

    # =========================================================================
    # EXTENSION 1B: Multi-participant LMM (random-intercept & AR(1) & 30d-z) vs wearscreen
    # (250 cohorts of k=20 wearers x 365 days each under S2 drift+jumps & S3 + steps)
    # =========================================================================
    print('\nRunning Extension 1B: Multi-participant LMM vs wearscreen (k=20, 365d, 250 cohorts)...')
    N_COHORTS = 250
    K_USERS = 20
    ext1b = {}
    for label, sname, b_true in [
        ('S2_null', 'S2_drift_devices', 0.0),
        ('S3_null', 'S3_plus_confounder', 0.0),
        ('S2_power_rho015', 'S2_drift_devices', 0.21),  # yields ~rho=0.15 in partial rank after attenuation
    ]:
        sc = SCENARIOS[sname]
        conf_t = (1, 2) if sc['conf'] > 0 else ()
        couple = {(1, 2): b_true} if b_true > 0 else None
        hits = dict(lmm_raw_ri=0, lmm_raw_rs=0, lmm_raw_ar1_ri=0, lmm_raw_ar1_rs=0, lmm_30dz_ri=0, wearscreen_pool=0)
        est_ws = []
        for _ in range(N_COHORTS):
            panel = [gen_person(rng, 365, 3, sc, present=0.54, couple=couple, conf_targets=conf_t) for _ in range(K_USERS)]
            p_mb, p_rs, _ = lmm_panel_test(panel, use_ar1=False, use_30d_z=False)
            p_ar_mb, p_ar_rs, _ = lmm_panel_test(panel, use_ar1=True, use_30d_z=False)
            p_z_mb, _, _ = lmm_panel_test(panel, use_ar1=False, use_30d_z=True)
            p_ws, r_ws = wearscreen_panel_test(rng, panel, n_perm=400)
            hits['lmm_raw_ri'] += int(p_mb < 0.05)
            hits['lmm_raw_rs'] += int(p_rs < 0.05)
            hits['lmm_raw_ar1_ri'] += int(p_ar_mb < 0.05)
            hits['lmm_raw_ar1_rs'] += int(p_ar_rs < 0.05)
            hits['lmm_30dz_ri'] += int(p_z_mb < 0.05)
            hits['wearscreen_pool'] += int(p_ws < 0.05)
            est_ws.append(r_ws)
        ext1b[label] = {k: round(v / N_COHORTS, 4) for k, v in hits.items()}
        ext1b[label]['mean_ws_rho'] = round(float(np.mean(est_ws)), 4)
        print(f"  {label:18s}: LMM_raw(RI)={ext1b[label]['lmm_raw_ri']:.3f} | LMM_raw(RS)={ext1b[label]['lmm_raw_rs']:.3f} | "
              f"LMM_AR1(RI)={ext1b[label]['lmm_raw_ar1_ri']:.3f} | LMM_30dz(RI)={ext1b[label]['lmm_30dz_ri']:.3f} | "
              f"wearscreen={ext1b[label]['wearscreen_pool']:.3f} (mean rho={ext1b[label]['mean_ws_rho']:+.3f})")
    out['ext1b_lmm_multi_participant'] = ext1b

    # =========================================================================
    # EXTENSION 2: Informative Missingness (MNAR) Stress Test
    # (500 reps x 730 days under S2_drift_devices, null & true rho~0.20 [b=0.28])
    # =========================================================================
    print('\nRunning Extension 2: Informative missingness (MNAR) stress test...')
    N_REP_2 = 500
    sc2 = SCENARIOS['S2_drift_devices']
    ext2 = {}
    for mnar in ('none', 'outcome_tail', 'exposure_tail', 'joint_collider'):
        res_m = {}
        for cond, b_val in [('null', 0.0), ('signal_rho020', 0.28)]:
            couple = {(1, 2): b_val} if b_val > 0 else None
            p_hits, rhos, days = 0, [], []
            n_ok = 0
            for _ in range(N_REP_2):
                # Slightly raise base present for MNAR so realized usable days stay ~350-400
                pres = 0.54 if mnar == 'none' else 0.66
                X, wd = gen_person(rng, 730, 3, sc2, present=pres, couple=couple, mnar=mnar)
                p_ws, r_ws, m = run_single_person_wearscreen(X, wd, 30, 7)
                if p_ws is None:
                    continue
                p_hits += int(p_ws < 0.05)
                rhos.append(r_ws)
                days.append(m)
                n_ok += 1
            res_m[cond] = dict(
                rate=round(p_hits / n_ok, 4),
                mean_rho=round(float(np.mean(rhos)), 4),
                median_days=int(np.median(days)),
                n_reps=n_ok,
            )
        ext2[mnar] = res_m
        print(f"  MNAR={mnar:15s} | Null FPR={res_m['null']['rate']:.3f} (mean rho={res_m['null']['mean_rho']:+.3f}, med d={res_m['null']['median_days']}) | "
              f"Power={res_m['signal_rho020']['rate']:.3f} (mean rho={res_m['signal_rho020']['mean_rho']:+.3f})")
    out['ext2_mnar_missingness'] = ext2

    # =========================================================================
    # EXTENSION 3A: Rolling Baseline Window Sensitivity Sweep (W = 7, 14, 30, 60, 90)
    # =========================================================================
    print('\nRunning Extension 3A: Rolling-window sensitivity (W = 7, 14, 30, 60, 90 days)...')
    N_REP_3 = 500
    ext3a = {}
    for W, min_p in [(7, 4), (14, 5), (30, 7), (60, 7), (90, 7)]:
        fp_s2, fp_s3, pw_s2, med_d = 0, 0, 0, []
        n2 = n3 = npw = 0
        for _ in range(N_REP_3):
            X2, wd2 = gen_person(rng, 730, 3, SCENARIOS['S2_drift_devices'], present=0.54)
            p2, _, m2 = run_single_person_wearscreen(X2, wd2, W, min_p)
            if p2 is not None:
                fp_s2 += int(p2 < 0.05); n2 += 1; med_d.append(m2)
            X3, wd3 = gen_person(rng, 730, 3, SCENARIOS['S3_plus_confounder'], present=0.54, conf_targets=(1, 2))
            p3, _, _ = run_single_person_wearscreen(X3, wd3, W, min_p)
            if p3 is not None:
                fp_s3 += int(p3 < 0.05); n3 += 1
            Xp, wdp = gen_person(rng, 730, 3, SCENARIOS['S2_drift_devices'], present=0.54, couple={(1, 2): 0.28})
            pp, _, _ = run_single_person_wearscreen(Xp, wdp, W, min_p)
            if pp is not None:
                pw_s2 += int(pp < 0.05); npw += 1
        ext3a[f'W{W}'] = dict(
            window=W, min_prior=min_p,
            fpr_S2_drift=round(fp_s2 / n2, 4),
            fpr_S3_conf=round(fp_s3 / n3, 4),
            power_rho020=round(pw_s2 / npw, 4),
            median_days=int(np.median(med_d)),
        )
        print(f"  W={W:2d}d (min_prior={min_p}): S2 FPR={ext3a[f'W{W}']['fpr_S2_drift']:.3f} | "
              f"S3 FPR={ext3a[f'W{W}']['fpr_S3_conf']:.3f} | Power(rho~0.20)={ext3a[f'W{W}']['power_rho020']:.3f} | med_d={ext3a[f'W{W}']['median_days']}")
    out['ext3a_window_sensitivity'] = ext3a

    # =========================================================================
    # EXTENSION 3B: Non-Gaussian Heavy-Tailed (Student-t3) & Skewed (Log-Normal) Stress Test
    # =========================================================================
    print('\nRunning Extension 3B: Heavy-tailed (Student-t3) & skewed (log-normal) stress test...')
    ext3b = {}
    for dist in ('normal', 't3', 'lognormal'):
        fp_s2, fp_s3, pw_s2 = 0, 0, 0
        n2 = n3 = npw = 0
        for _ in range(N_REP_3):
            X2, wd2 = gen_person(rng, 730, 3, SCENARIOS['S2_drift_devices'], present=0.54, dist=dist)
            p2, _, _ = run_single_person_wearscreen(X2, wd2, 30, 7)
            if p2 is not None:
                fp_s2 += int(p2 < 0.05); n2 += 1
            X3, wd3 = gen_person(rng, 730, 3, SCENARIOS['S3_plus_confounder'], present=0.54, conf_targets=(1, 2), dist=dist)
            p3, _, _ = run_single_person_wearscreen(X3, wd3, 30, 7)
            if p3 is not None:
                fp_s3 += int(p3 < 0.05); n3 += 1
            Xp, wdp = gen_person(rng, 730, 3, SCENARIOS['S2_drift_devices'], present=0.54, couple={(1, 2): 0.28}, dist=dist)
            pp, _, _ = run_single_person_wearscreen(Xp, wdp, 30, 7)
            if pp is not None:
                pw_s2 += int(pp < 0.05); npw += 1
        ext3b[dist] = dict(
            fpr_S2_drift=round(fp_s2 / n2, 4),
            fpr_S3_conf=round(fp_s3 / n3, 4),
            power_rho020=round(pw_s2 / npw, 4),
        )
        print(f"  dist={dist:10s}: S2 FPR={ext3b[dist]['fpr_S2_drift']:.3f} | S3 FPR={ext3b[dist]['fpr_S3_conf']:.3f} | Power={ext3b[dist]['power_rho020']:.3f}")
    out['ext3b_nongaussian'] = ext3b

    out['elapsed_s'] = round(time.perf_counter() - t0, 1)
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, 'simulation_extensions.json')
    with open(dst, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f'\nWrote {dst} in {out["elapsed_s"]} s')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output')
