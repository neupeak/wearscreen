"""Upgraded simulation & commercial-heuristic benchmark for npj Digital Medicine submission.

Usage:
  Full run (~4 min):   python3 code/simulation_npj.py output/simulation.json output
  Incremental Tier-A:  python3 code/simulation_npj.py output/simulation.json output --update-tier-a
"""
from __future__ import annotations

import collections
import datetime as dt
import itertools
import json
import math
import pathlib
import pickle
import sys
import warnings

import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm, pearsonr, rankdata, spearmanr, t as tdist, ttest_ind

warnings.filterwarnings('ignore', category=RuntimeWarning)

SEED = 20261019
QUICK = '--quick' in sys.argv
UPDATE_TIER_A = '--update-tier-a' in sys.argv
REPS = 0.2 if QUICK else 1.0

SCENARIOS = {
    'S0_white':           dict(slow=0.0,  phi=0.0, wd=0.0, shared=False, conf=0.0),
    'S1_autocorrelated':  dict(slow=0.0,  phi=0.5, wd=0.0, shared=False, conf=0.0),
    'S2_drift_devices':   dict(slow=0.35, phi=0.2, wd=0.2, shared=True,  conf=0.0),
    'S3_plus_confounder': dict(slow=0.35, phi=0.2, wd=0.2, shared=True,  conf=0.4),
}
TYPICAL = SCENARIOS['S2_drift_devices']
WEAR = dict(typical=0.54, good=0.90)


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


def hac_p(ex, ey):
    """Newey-West HAC two-sided p-value for correlation between mean-zero residual series ex and ey."""
    n = len(ex)
    x = (ex - ex.mean()) / (ex.std() + 1e-12)
    y = (ey - ey.mean()) / (ey.std() + 1e-12)
    r = float(np.mean(x * y))
    u = (x * y) - r * (x * x)
    L = max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    gamma0 = float(np.dot(u, u) / n)
    v = gamma0
    for lag in range(1, min(L + 1, n)):
        w = 1.0 - lag / (L + 1.0)
        v += 2.0 * w * float(np.dot(u[:-lag], u[lag:]) / n)
    se = math.sqrt(max(v, 1e-12) / n)
    return float(2.0 * norm.sf(abs(r) / se))


def zscore(x):
    v = np.nan_to_num(x)
    c = (~np.isnan(x)).astype(float)
    cs = np.concatenate([[0], np.cumsum(v)])
    cq = np.concatenate([[0], np.cumsum(v * v)])
    cc = np.concatenate([[0], np.cumsum(c)])
    i = np.arange(len(x))
    lo = np.maximum(0, i - 30)
    n = cc[i] - cc[lo]
    s = cs[i] - cs[lo]
    q = cq[i] - cq[lo]
    with np.errstate(all='ignore'):
        m = s / n
        sd = np.sqrt(np.maximum(q / n - m * m, 0))
        z = (x - m) / sd
    z[(n < 7) | ~(sd > 1e-9) | np.isnan(x)] = np.nan
    return z


def bh(p, q=0.05):
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    passed = np.zeros(m, bool)
    kmax = max([k for k in range(m) if p[order[k]] <= (k + 1) / m * q], default=-1)
    passed[order[:kmax + 1]] = True
    return passed


def wd_dummies(wd):
    return np.stack([(wd == k).astype(float) for k in range(6)], 1)


def ar1(rng, n, phi):
    burn = 50
    x = lfilter([1.0], [1.0, -phi], rng.standard_normal(n + burn))[burn:]
    return x / x.std()


def smooth_walk(rng, n):
    w = np.cumsum(rng.standard_normal(n))
    k = np.ones(60) / 60
    s = np.convolve(np.pad(w, 30, mode='edge'), k, mode='same')[30:30 + n]
    return (s - s.mean()) / (s.std() + 1e-12)


def person(rng, n, n_metrics, sc, present=0.62, couple=None, conf_targets=()):
    t = np.arange(n)
    wd = (t + int(rng.integers(7))) % 7
    season = np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi))
    k_dev = max(1, rng.poisson(n / 1100)) if sc['shared'] else 0
    dev_at = np.sort(rng.integers(0, n, k_dev))
    fast = np.stack([ar1(rng, n, sc['phi']) for _ in range(n_metrics)], 1)
    for j in conf_targets:
        fast[:, j] = sc['conf'] * fast[:, 0] + math.sqrt(1 - sc['conf'] ** 2) * fast[:, j]
    for (i, j), b in (couple or {}).items():
        fast[:, j] = b * fast[:, i] + math.sqrt(1 - b * b) * fast[:, j]
    X = np.empty((n, n_metrics))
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
        X[:, j] = math.sqrt(sc['slow']) * slow + sc['wd'] * wdeff[wd] + math.sqrt(max(fs, 0.05)) * fast[:, j]
    wear = rng.random(n) < present / 0.88
    for _ in range(rng.poisson(n / 180)):
        a = int(rng.integers(n))
        wear[a:a + int(rng.integers(3, 15))] = False
    for j in range(n_metrics):
        X[~(wear & (rng.random(n) < 0.97)), j] = np.nan
    return X, wd, dev_at


def prewhiten_col(x, wd):
    ok = ~np.isnan(x)
    r = np.full_like(x, np.nan)
    r[ok] = resid(x[ok], wd_dummies(wd)[ok])
    consec = ~np.isnan(r[:-1]) & ~np.isnan(r[1:])
    if consec.sum() < 15:
        return r
    phi = float(np.dot(r[:-1][consec], r[1:][consec]) / (np.dot(r[:-1][consec], r[:-1][consec]) + 1e-12))
    phi = max(-0.95, min(0.95, phi))
    u = np.full_like(x, np.nan)
    idx = np.where(consec)[0] + 1
    u[idx] = r[idx] - phi * r[idx - 1]
    return u


def median_split_stats(xv, yv):
    """Commercial 'Journal / Habit Card' primitive: split observed days at median(X), compare mean(Y)."""
    med = float(np.median(xv))
    hi = xv > med
    lo = ~hi
    if hi.sum() < 10 or lo.sum() < 10:
        return 0.0, 1.0
    sy = float(np.std(yv, ddof=1)) + 1e-12
    d = abs(float(np.mean(yv[hi]) - np.mean(yv[lo]))) / sy
    pw = float(ttest_ind(yv[hi], yv[lo], equal_var=False).pvalue)
    return d, pw


def methods_pair_extended(X, wd, dev_at=(), ix=1, iy=2, isteps=0):
    Z = np.stack([zscore(X[:, j]) for j in range(X.shape[1])], 1)
    WD = wd_dummies(wd)
    t_idx = np.arange(len(wd), dtype=float)
    out = {}

    m = ~np.isnan(X[:, ix]) & ~np.isnan(X[:, iy])
    out['naive_pearson_raw'] = float(pearsonr(X[m, ix], X[m, iy])[1])

    # Commercial median-split habit card (Welch p < 0.05)
    _, pw_med = median_split_stats(X[m, ix], X[m, iy])
    out['app_median_split_welch'] = pw_med

    ml = ~np.isnan(X[:, ix]) & ~np.isnan(X[:, iy]) & ~np.isnan(X[:, isteps])
    Cl = np.column_stack([t_idx[ml] / len(wd), WD[ml], X[ml, isteps]])
    rl, _, _ = partial_rank(X[ml, ix], X[ml, iy], Cl)
    nl, kl = int(ml.sum()), Cl.shape[1]
    ttl = rl * math.sqrt((nl - 2 - kl) / max(1 - rl * rl, 1e-12))
    out['linear_detrend_partial_t'] = float(2 * tdist.sf(abs(ttl), nl - 2 - kl))

    ux = prewhiten_col(X[:, ix], wd)
    uy = prewhiten_col(X[:, iy], wd)
    us = prewhiten_col(X[:, isteps], wd)
    mp = ~np.isnan(ux) & ~np.isnan(uy) & ~np.isnan(us)
    rp, _, _ = partial_rank(ux[mp], uy[mp], us[mp, None])
    np_, kp = int(mp.sum()), 1
    ttp = rp * math.sqrt((np_ - 2 - kp) / max(1 - rp * rp, 1e-12))
    out['ar1_prewhiten_partial_t'] = float(2 * tdist.sf(abs(ttp), np_ - 2 - kp))

    dX = X[1:] - X[:-1]
    md = ~np.isnan(dX[:, ix]) & ~np.isnan(dX[:, iy]) & ~np.isnan(dX[:, isteps])
    Cd = np.column_stack([WD[1:][md], dX[md, isteps]])
    rd, exd, eyd = partial_rank(dX[md, ix], dX[md, iy], Cd)
    nd, kd = int(md.sum()), Cd.shape[1]
    ttd = rd * math.sqrt((nd - 2 - kd) / max(1 - rd * rd, 1e-12))
    out['first_diff_partial_t'] = float(2 * tdist.sf(abs(ttd), nd - 2 - kd))
    out['first_diff_partial_shift'] = float(shift_p(exd, eyd))

    mz0 = ~np.isnan(Z[:, ix]) & ~np.isnan(Z[:, iy])
    out['z_spearman_parametric'] = float(spearmanr(Z[mz0, ix], Z[mz0, iy])[1])

    mz = mz0 & ~np.isnan(Z[:, isteps])
    Cz = np.column_stack([WD[mz], Z[mz, isteps]])
    rz, exz, eyz = partial_rank(Z[mz, ix], Z[mz, iy], Cz)
    nz, kz = int(mz.sum()), Cz.shape[1]
    ttz = rz * math.sqrt((nz - 2 - kz) / max(1 - rz * rz, 1e-12))
    out['z_partial_parametric'] = float(2 * tdist.sf(abs(ttz), nz - 2 - kz))
    out['z_partial_hac'] = float(hac_p(exz, eyz))
    out['z_partial_shift (ours)'] = float(shift_p(exz, eyz))

    return out, nz, nd


def exp_A_extended():
    rng = np.random.default_rng(SEED)
    reps = int(1000 * REPS)
    res = {}
    for name, sc in SCENARIOS.items():
        P = collections.defaultdict(list)
        ns, nds = [], []
        for _ in range(reps):
            X, wd, dev = person(rng, 730, 3, sc, conf_targets=(1, 2))
            p, nz, nd = methods_pair_extended(X, wd, dev)
            ns.append(nz); nds.append(nd)
            for k, v in p.items():
                P[k].append(v)
        res[name] = dict(
            n_days_median=float(np.median(ns)),
            n_diff_days_median=float(np.median(nds)),
            reps=reps,
            fpr={k: float(np.mean(np.array(v) < 0.05)) for k, v in P.items()},
            mc_se={k: float(math.sqrt(np.mean(np.array(v) < 0.05) * (1 - np.mean(np.array(v) < 0.05)) / reps)) for k, v in P.items()},
        )
        print('A_ext', name, res[name]['fpr'], flush=True)
    return res


def screen_mixed(X, wd, planted_blocks, min_overlap=300, steps_col=0):
    nm = X.shape[1]
    Z = np.stack([zscore(X[:, j]) for j in range(nm)], 1)
    WD = wd_dummies(wd)
    n = len(wd)
    tests = []
    for a, b in itertools.permutations(range(nm), 2):
        for lag in (0, 1):
            if lag == 0 and a > b:
                continue
            xa = Z[:n - lag, a]; yb = Z[lag:, b]; ctrl = [WD[lag:]]
            if steps_col not in (a, b):
                ctrl.append(Z[lag:, steps_col:steps_col + 1])
            if lag:
                ctrl.append(Z[:n - 1, b:b + 1])
            C = np.column_stack(ctrl)
            ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(1)
            if ok.sum() < min_overlap:
                continue
            r, ex, ey = partial_rank(xa[ok], yb[ok], C[ok])
            h = len(ex) // 2
            r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
            r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
            xr = X[:n - lag, a]; yr = X[lag:, b]; okr = ~np.isnan(xr) & ~np.isnan(yr)
            r_raw, p_raw = spearmanr(xr[okr], yr[okr])
            d_med, p_med = median_split_stats(xr[okr], yr[okr])
            same_block = (a in planted_blocks and b in planted_blocks and planted_blocks[a] == planted_blocks[b])
            true_same_day = bool(same_block and lag == 0)
            strict_null = not same_block
            tests.append(dict(
                a=a, b=b, lag=lag, rho=r, p=shift_p(ex, ey), r1=r1, r2=r2,
                p_param=float(2 * tdist.sf(abs(r * math.sqrt((len(ex) - 2 - C.shape[1]) / max(1 - r * r, 1e-12))), len(ex) - 2 - C.shape[1])),
                r_raw=float(r_raw), p_naive=float(p_raw),
                d_med=d_med, p_med=p_med,
                true_same_day=true_same_day, strict_null=strict_null,
            ))
    p = np.array([t['p'] for t in tests])
    pn = np.array([t['p_naive'] for t in tests])
    pp = np.array([t['p_param'] for t in tests])
    r_raw = np.abs(np.array([t['r_raw'] for t in tests]))
    d_med = np.array([t['d_med'] for t in tests])
    p_med = np.array([t['p_med'] for t in tests])

    fdr = bh(p)
    fdr_naive = bh(pn)
    fdr_param = bh(pp)
    keep = lambda t: abs(t['rho']) >= 0.10 and np.sign(t['r1']) == np.sign(t['r2']) and min(abs(t['r1']), abs(t['r2'])) >= 0.05
    stable = np.array([f and keep(t) for t, f in zip(tests, fdr)])
    stable_param = np.array([f and keep(t) for t, f in zip(tests, fdr_param)])
    is_null = np.array([t['strict_null'] for t in tests])
    is_true = np.array([t['true_same_day'] for t in tests])

    # Commercial heuristic 1: Median-split Habit/Journal Card (|d| >= 0.20 SD, or Welch p < 0.05 & |d| >= 0.15)
    sel_med_d20 = d_med >= 0.20
    sel_med_welch = (p_med < 0.05) & (d_med >= 0.15)

    # Commercial heuristic 2: Top-10 Personal Insights Feed ranked by |r_raw| (>= 0.15)
    sel_top10_raw = np.zeros(len(tests), bool)
    elig = np.where(r_raw >= 0.15)[0]
    if len(elig) > 0:
        top_idx = elig[np.argsort(-r_raw[elig])[:10]]
        sel_top10_raw[top_idx] = True

    def stats_for(sel):
        tot = int(sel.sum())
        fp = int((sel & is_null).sum())
        tp = int((sel & is_true).sum())
        return dict(total=tot, false_pos=fp, true_pos=tp, fdp=(fp / tot if tot > 0 else 0.0))

    return dict(
        m=len(tests), n_strict_null=int(is_null.sum()), n_planted=int(is_true.sum()),
        naive_bh=stats_for(fdr_naive),
        app_median_d20=stats_for(sel_med_d20),
        app_median_welch05=stats_for(sel_med_welch),
        app_top10_raw=stats_for(sel_top10_raw),
        shift_p05=stats_for(p < 0.05),
        shift_bh=stats_for(fdr),
        full_screen=stats_for(stable),
        param_full_screen=stats_for(stable_param),
    )


def exp_B_mixed(cal_typ):
    rng = np.random.default_rng(SEED + 202)
    bs, rhos = np.array(cal_typ['b']), np.array(cal_typ['rho'])
    b_for = lambda r: float(np.interp(r, rhos, bs))
    planted_rhos = [0.50, 0.50, 0.50, 0.25, 0.25, 0.25, 0.20, 0.20, 0.20]
    couple = {}
    blocks = {}
    for idx_b, target_r in enumerate(planted_rhos):
        i, j = 1 + 2 * idx_b, 2 + 2 * idx_b
        couple[(i, j)] = b_for(target_r)
        blocks[i] = blocks[j] = idx_b
    reps = int(200 * REPS)
    rule_names = (
        'naive_bh', 'app_median_d20', 'app_median_welch05', 'app_top10_raw',
        'shift_p05', 'shift_bh', 'full_screen', 'param_full_screen'
    )
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    meta = {}
    for _ in range(reps):
        X, wd, _ = person(rng, 2726, 19, TYPICAL, couple=couple)
        s = screen_mixed(X, wd, blocks)
        meta = dict(m=s['m'], n_strict_null=s['n_strict_null'], n_planted=s['n_planted'])
        for rule in rule_names:
            for k, v in s[rule].items():
                agg[rule][k].append(v)
    summary = {}
    for rule, d in agg.items():
        summary[rule] = {
            k: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / math.sqrt(len(v))))
            for k, v in d.items()
        }
        summary[rule]['share_any_fp'] = float(np.mean(np.array(d['false_pos']) > 0))
    out = dict(reps=reps, n_days=2726, n_metrics=19, planted_rhos=planted_rhos, **meta, rules=summary)
    print('B_mix app_median_d20:', out['rules']['app_median_d20'], flush=True)
    print('B_mix app_top10_raw:', out['rules']['app_top10_raw'], flush=True)
    print('B_mix full_screen:', out['rules']['full_screen'], flush=True)
    return out


def exp_C_power_comparison(cal_typ):
    rng = np.random.default_rng(SEED + 303)
    bs, rhos = np.array(cal_typ['b']), np.array(cal_typ['rho'])
    b20 = float(np.interp(0.20, rhos, bs))
    lengths = [90, 120, 180, 270, 365, 545, 730, 1095]
    reps = int(400 * REPS)
    res = {}
    for L in lengths:
        hit_z_shift = hit_z_hac = hit_diff_shift = 0
        ns_z, ns_d = [], []
        for _ in range(reps):
            X, wd, _ = person(rng, L, 3, TYPICAL, present=WEAR['typical'], couple={(1, 2): b20}, conf_targets=(1, 2))
            WD = wd_dummies(wd)
            Z = np.stack([zscore(X[:, j]) for j in range(3)], 1)
            mz = ~np.isnan(Z[:, 1]) & ~np.isnan(Z[:, 2]) & ~np.isnan(Z[:, 0])
            ns_z.append(int(mz.sum()))
            if mz.sum() >= 25:
                _, exz, eyz = partial_rank(Z[mz, 1], Z[mz, 2], np.column_stack([WD[mz], Z[mz, 0]]))
                hit_z_shift += shift_p(exz, eyz) < 0.05
                hit_z_hac += hac_p(exz, eyz) < 0.05
            dX = X[1:] - X[:-1]
            md = ~np.isnan(dX[:, 1]) & ~np.isnan(dX[:, 2]) & ~np.isnan(dX[:, 0])
            ns_d.append(int(md.sum()))
            if md.sum() >= 25:
                _, exd, eyd = partial_rank(dX[md, 1], dX[md, 2], np.column_stack([WD[1:][md], dX[md, 0]]))
                hit_diff_shift += shift_p(exd, eyd) < 0.05
        res[str(L)] = dict(
            eligible_days_median=float(np.median(ns_z)),
            consec_diff_days_median=float(np.median(ns_d)),
            power_z_shift=hit_z_shift / reps,
            power_z_hac=hit_z_hac / reps,
            power_first_diff_shift=hit_diff_shift / reps,
        )
    return dict(reps=reps, rho=0.20, present=WEAR['typical'], results=res)


def exp_F_trend_alert():
    """Benchmark 90-day vs prior-275-day consumer Trend Alerts against sustained 3-month MAD screening under drift + device jumps (zero true intervention)."""
    rng = np.random.default_rng(SEED + 606)
    reps = int(1000 * REPS)
    n_metrics = 7
    alert_welch_metrics, alert_d35_metrics, alert_mad3_metrics = [], [], []
    for _ in range(reps):
        X, _, _ = person(rng, 730, n_metrics, TYPICAL, present=WEAR['typical'])
        c_w = c_d = c_m = 0
        for j in range(n_metrics):
            col = X[:, j]
            prior = col[365:640];prior = prior[~np.isnan(prior)]
            rec90 = col[640:730];rec90 = rec90[~np.isnan(rec90)]
            if len(prior) >= 30 and len(rec90) >= 15:
                sd_all = float(np.nanstd(col[365:730], ddof=1)) + 1e-12
                d_shift = abs(float(np.mean(rec90) - np.mean(prior))) / sd_all
                pw = float(ttest_ind(rec90, prior, equal_var=False).pvalue)
                if pw < 0.01 and d_shift >= 0.25:
                    c_w += 1
                if d_shift >= 0.35:
                    c_d += 1
            # Sustained >=3-month MAD >= 3 check on the final 3 months vs preceding 6 months
            m_meds = []
            for m_idx in range(24):
                vals = col[m_idx * 30:(m_idx + 1) * 30]
                vals = vals[~np.isnan(vals)]
                m_meds.append(float(np.median(vals)) if len(vals) >= 10 else np.nan)
            flags = []
            for m_idx in (21, 22, 23):
                ref = [m_meds[k] for k in range(m_idx - 6, m_idx) if not np.isnan(m_meds[k])]
                if len(ref) >= 4 and not np.isnan(m_meds[m_idx]):
                    rmed = float(np.median(ref))
                    mad = float(np.median(np.abs(np.array(ref) - rmed))) * 1.4826
                    scale = max(mad, 0.15)
                    z_rob = (m_meds[m_idx] - rmed) / scale
                    flags.append(np.sign(z_rob) if abs(z_rob) >= 3.0 else 0.0)
                else:
                    flags.append(0.0)
            if all(f != 0 and f == flags[0] for f in flags):
                c_m += 1
        alert_welch_metrics.append(c_w)
        alert_d35_metrics.append(c_d)
        alert_mad3_metrics.append(c_m)

    def summarize_alerts(arr):
        a = np.array(arr, dtype=float)
        return dict(
            false_alerts_per_user_mean=round(float(np.mean(a)), 2),
            per_metric_fpr=round(float(np.mean(a) / n_metrics), 3),
            share_users_any_false_alert=round(float(np.mean(a > 0)), 3),
        )

    out = dict(
        reps=reps,
        n_metrics=n_metrics,
        trend_90v275_welch01_d25=summarize_alerts(alert_welch_metrics),
        trend_90v275_d35=summarize_alerts(alert_d35_metrics),
        sustained_3mo_mad3=summarize_alerts(alert_mad3_metrics),
    )
    print('F_trend_alert:', json.dumps(out, indent=1), flush=True)
    return out


def exp_G_discovery_audit(outdir: str, prev: dict | None = None):
    """Evaluate commercial app heuristics on the real 7.5-year Apple Watch discovery record if raw.pkl is available."""
    raw_path = pathlib.Path(outdir) / 'raw.pkl'
    weather_path = pathlib.Path(outdir) / 'shanghai_weather.json'
    results_path = pathlib.Path(outdir) / 'results.json'
    if not (raw_path.exists() and weather_path.exists() and results_path.exists()):
        return prev
    raw = pickle.load(open(raw_path, 'rb'))
    R = json.load(open(results_path))
    hrv, env, phones, steps = raw['hrv'], raw['env'], raw['phones'], raw['steps']
    env_st = [e[0] for e in env]; ph_st = [p[0] for p in phones]

    d0, d1 = dt.date(2019, 1, 1), dt.date(2026, 6, 18)
    days = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    idx = {d: i for i, d in enumerate(days)}
    series = {}
    by = collections.defaultdict(list)
    for h in hrv:
        if 7 <= h['start'].hour < 22:
            by[h['start'].date()].append(h['sdnn'])
    series['hrv'] = {d: float(np.median(v)) for d, v in by.items() if len(v) >= 2}
    for k, dd in raw['daily_median'].items():
        series[k] = {dt.date.fromisoformat(d): v for d, v in dd.items()}
    for k, dd in raw['daily_sum'].items():
        series[k] = {dt.date.fromisoformat(d): v for d, v in dd.items()}
    st_by = collections.defaultdict(float)
    for s0, _, v in steps:
        st_by[s0.date()] += v
    series['steps'] = dict(st_by)

    import bisect
    def energy_avg_local(samples, starts, t0, t1, min_cover_s):
        lo = bisect.bisect_left(starts, t0 - dt.timedelta(hours=1))
        hi = bisect.bisect_right(starts, t1)
        e = w = 0.0
        for s0, s1, v in samples[lo:hi]:
            a, b = max(s0, t0), min(s1, t1)
            if b > a:
                dur = (b - a).total_seconds(); w += dur; e += dur * (10.0 ** (v / 10.0))
        return 10.0 * math.log10(e / w) if w >= min_cover_s else None

    series['env'] = {}
    series['phones'] = {}
    for d in days:
        v_env = energy_avg_local(env, env_st, dt.datetime(d.year, d.month, d.day, 7), dt.datetime(d.year, d.month, d.day, 22), 3600)
        if v_env is not None:
            series['env'][d] = v_env
        v_ph = energy_avg_local(phones, ph_st, dt.datetime(d.year, d.month, d.day, 0), dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=24), 600)
        if v_ph is not None:
            series['phones'][d] = v_ph

    W = json.load(open(weather_path))['daily']
    for k, name in [('temperature_2m_max', 'tmax'), ('relative_humidity_2m_mean', 'humidity'), ('sunshine_duration', 'sunshine')]:
        series[name] = {dt.date.fromisoformat(t): v for t, v in zip(W['time'], W[k]) if v is not None}

    scan_metrics = ['hrv', 'rhr', 'walkHR', 'spo2', 'walkSpeed', 'stepLen', 'doubleSupport', 'asym', 'stairUp',
                    'steps', 'exercise', 'stand', 'flights', 'phones', 'env', 'tmax', 'humidity', 'sunshine', 'daylight']
    fam = dict(hrv='cardiac', rhr='cardiac', walkHR='cardiac', spo2='spo2', walkSpeed='gait', stepLen='gait', doubleSupport='gait',
               asym='gait', stairUp='gait', steps='activity', exercise='activity', stand='activity', flights='activity',
               phones='audio', env='audio', tmax='weather', humidity='weather', sunshine='weather', daylight='light')

    RAW = np.full((len(days), len(scan_metrics)), np.nan)
    for j, k in enumerate(scan_metrics):
        for d, v in series.get(k, {}).items():
            if d in idx:
                RAW[idx[d], j] = v

    surv_set = {(s['x'], s['y'], s['lag']) for s in R['scan']['stable']}
    F_scan = pickle.load(open(pathlib.Path(outdir) / 'figdata.pkl', 'rb'))['scan']

    n_med_d20 = n_med_welch = 0
    cross_raw_candidates = []
    for item in F_scan:
        a, b, lag = item['x'], item['y'], item['lag']
        ia, ib = scan_metrics.index(a), scan_metrics.index(b)
        xr = RAW[:len(days) - lag, ia]; yr = RAW[lag:, ib]
        ok = ~np.isnan(xr) & ~np.isnan(yr)
        d_med, pw_med = median_split_stats(xr[ok], yr[ok])
        r_raw = float(spearmanr(xr[ok], yr[ok])[0])
        if d_med >= 0.20:
            n_med_d20 += 1
        if pw_med < 0.05 and d_med >= 0.15:
            n_med_welch += 1
        if fam[a] != fam[b]:
            cross_raw_candidates.append(dict(
                x=a, y=b, lag=lag, r_raw=round(r_raw, 3), rho_screen=round(float(item['rho']), 3),
                survived_screen=((a, b, lag) in surv_set),
            ))

    cross_raw_candidates.sort(key=lambda d: -abs(d['r_raw']))
    top10_cross = cross_raw_candidates[:10]
    top10_false_or_trivial = sum(
        1 for c in top10_cross
        if (not c['survived_screen'])
        or ('exercise' in {c['x'], c['y']} and ({c['x'], c['y']} & {'walkSpeed', 'stepLen', 'doubleSupport', 'walkHR', 'stairUp'}))
        or (({c['x'], c['y']} & {'env', 'phones'}) and ({c['x'], c['y']} & {'steps', 'stand', 'walkSpeed', 'stepLen'}))
    )

    out = dict(
        n_tests=len(F_scan),
        app_median_d20_flagged=n_med_d20,
        app_median_welch05_flagged=n_med_welch,
        screen_survived=len(surv_set),
        top10_cross_domain_raw=top10_cross,
        top10_cross_non_novel_count=top10_false_or_trivial,
    )
    print('G_discovery_audit:', json.dumps(out, indent=1), flush=True)
    return out


def main(base_sim_json, outdir):
    out_path = pathlib.Path(outdir) / 'simulation_npj.json'
    if UPDATE_TIER_A and out_path.exists():
        out = json.load(open(out_path))
        base = json.load(open(base_sim_json))
        if 'app_median_split_welch' not in out.get('A_type1_extended', {}).get('S0_white', {}).get('fpr', {}):
            out['A_type1_extended'] = exp_A_extended()
    else:
        base = json.load(open(base_sim_json))
        out = dict(base)
        out['A_type1_extended'] = exp_A_extended()
        out['C_power_comparison_rho20'] = exp_C_power_comparison(base['coupling_calibration']['typical'])

    if not UPDATE_TIER_A or 'app_median_d20' not in out.get('B_screen_mixed', {}).get('rules', {}):
        out['B_screen_mixed'] = exp_B_mixed(base['coupling_calibration']['typical'])
    out['F_trend_alert_benchmark'] = exp_F_trend_alert()
    out['G_discovery_app_audit'] = exp_G_discovery_audit(outdir, out.get('G_discovery_app_audit'))

    # Attach standalone wearscreen latency benchmark
    _repo_root = pathlib.Path(__file__).resolve().parent.parent
    for _cand in (_repo_root / 'package', _repo_root):
        if (_cand / 'examples').is_dir():
            sys.path.insert(0, str(_cand))
            break
    from examples.benchmark_latency import run_benchmark
    out['H_latency_benchmark'] = run_benchmark(reps=20)
    print('H_latency_benchmark:', json.dumps(out['H_latency_benchmark'], indent=1), flush=True)

    json.dump(out, open(out_path, 'w'), indent=1, default=float)
    print('wrote', out_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
