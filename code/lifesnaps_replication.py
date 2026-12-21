"""Prespecified external validation of wearscreen on the public LifeSnaps dataset (N = 71).

Usage:
    python3 code/lifesnaps_replication.py data/lifesnaps/daily_fitbit_sema_df_unprocessed.csv output

Dataset: LifeSnaps (Yfantidou et al., Scientific Data 9, 663, 2022; Zenodo DOI: 10.5281/zenodo.7229547,
CC BY 4.0; Aristotle University of Thessaloniki IRB Protocol 43661/2021).
71 adults across 4 European sites wearing Fitbit Sense watches (April 2021 - January 2022), with nocturnal
HRV (RMSSD), resting/NREM/daily heart rate, SpO2, respiratory rate, nightly skin temperature, activity,
sleep architecture, Fitbit Stress Management Score, and daily EMA mood reports.

All protocol parameters match pmdata_replication.py verbatim (zero tuning):
  * 30-day causal within-person z-score (>= 7 prior valid days)
  * rank partial correlation adjusting for 6 weekday dummies (+ Watch steps z-score unless steps is in
    the pair; + same-day outcome Y_d for next-day lag=1 pairs)
  * >= 40 overlapping valid days per participant and >= 5 contributing participants
  * pooled Fisher-z weighted by (n - 3 - k), tested against 2,000 independent per-participant circular
    shifts (min_shift = max(7, n // 10)), BH-FDR q = 0.05, |rho| >= 0.10, pooled split-half agreement
    (identical sign and both |rho| >= 0.05).

Every metric, domain family, definitional/contextual rule, zero-sentinel cleaning rule, and physiological
positive control below was fixed before any pairwise correlation was computed.
"""
from __future__ import annotations

import collections
import csv
import itertools
import json
import os
import pickle
import sys
from datetime import date, timedelta

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr, wilcoxon

SEED = 20261217
rng = np.random.default_rng(SEED)
MIN_DAYS, MIN_PARTICIPANTS, N_PERM, MIN_SHIFT = 40, 5, 2000, 7
WORN_MIN_STEPS = 500

FAMILY = dict(
    rmssd='cardiac', rhr='cardiac', nremhr='cardiac', bpm='cardiac',
    spo2='respiratory_thermal', resp_rate='respiratory_thermal', temp_night='respiratory_thermal',
    steps='activity', exercise='activity', light='activity', sedentary='activity', zone='activity',
    sleep_dur='sleep', sleep_eff='sleep', sleep_deep='sleep', sleep_rem='sleep',
    stress_score='composite_score',
    happy='self_report', tired='self_report', tense='self_report', rested='self_report',
)
METRICS = list(FAMILY)

# Prespecified definitional couplings built into device/vendor score definitions:
DEFINITIONAL = [
    # Fitbit Stress Management Score explicitly combines responsiveness (HR/HRV), exertion (activity), and sleep
    ({'stress_score'}, {'rmssd', 'rhr', 'nremhr', 'bpm', 'steps', 'exercise', 'light', 'sedentary', 'zone',
                        'sleep_dur', 'sleep_eff', 'sleep_deep', 'sleep_rem'}),
    # Heart-rate zone minutes are defined as minutes above HR thresholds
    ({'zone'}, {'rhr', 'bpm', 'nremhr'}),
    # Fitbit sedentary minutes exclude sleep time (24-h compositional constraint, matching PMData rule)
    ({'sedentary'}, {'sleep_dur', 'sleep_eff', 'sleep_deep', 'sleep_rem'}),
]

# Prespecified contextual co-occurrences:
# 24-h average heart rate (bpm) rises mechanically during daytime movement (rhr/nremhr/rmssd kept free!)
CONTEXTUAL = [
    ({'bpm'}, {'steps', 'exercise', 'light', 'sedentary'}),
]

# Prespecified physiological & definitional controls checked regardless of screen survival:
POSITIVE_CONTROLS = [
    dict(x='rmssd', y='rhr', lag=0, expected=-1, kind='physiological',
         why='higher nocturnal HRV (RMSSD) accompanies lower resting heart rate'),
    dict(x='rmssd', y='nremhr', lag=0, expected=-1, kind='physiological',
         why='higher nocturnal HRV accompanies lower NREM sleeping heart rate'),
    dict(x='sleep_dur', y='tired', lag=0, expected=-1, kind='physiological',
         why='longer sleep duration lowers daytime tiredness EMA'),
    dict(x='sleep_dur', y='rested', lag=0, expected=+1, kind='physiological',
         why='longer sleep duration increases daytime rested/relaxed EMA'),
    dict(x='stress_score', y='sleep_dur', lag=0, expected=+1, kind='definitional',
         why='Fitbit Stress Management Score incorporates sleep points (higher = lower physical stress)'),
]


def category(a: str, b: str) -> str:
    if FAMILY[a] == FAMILY[b]:
        return 'same_domain'
    pair = {a, b}
    for x, y in DEFINITIONAL:
        if pair & x and pair & y:
            return 'definitional'
    for x, y in CONTEXTUAL:
        if pair & x and pair & y:
            return 'contextual'
    return 'other_cross'


# ------------------------------------------------------------------ identical statistical helpers
def resid(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_rank(x, y, C):
    ex, ey = resid(rankdata(x), C), resid(rankdata(y), C)
    return float(np.corrcoef(ex, ey)[0, 1]), ex, ey


def circ_corr(ex, ey):
    n = len(ex)
    return np.fft.irfft(np.conj(np.fft.rfft(ex)) * np.fft.rfft(ey), n) / (np.linalg.norm(ex) * np.linalg.norm(ey))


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


def random_effects(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    k = len(est)
    w = 1 / se ** 2
    fe = np.sum(w * est) / np.sum(w)
    q = float(np.sum(w * (est - fe) ** 2))
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    return dict(
        rho=float(np.tanh(np.sum(ws * est) / np.sum(ws))),
        tau2=float(tau2),
        I2=float(max(0.0, (q - (k - 1)) / q)) if k > 1 and q > 0 else 0.0,
    )


# ------------------------------------------------------------------ loading LifeSnaps daily CSV
def pfloat(val, positive_only=False):
    s = (val or '').strip()
    if not s or s.lower() in ('nan', 'none', 'null'):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not np.isfinite(v):
        return None
    if positive_only and v <= 0:
        return None
    return v


def load_all_participants(csv_path: str):
    per_user = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        for r in csv.DictReader(f):
            uid = (r.get('id') or '').strip()
            d = (r.get('date') or '').strip()[:10]
            if not uid or len(d) != 10:
                continue
            S = per_user[uid]
            # Daytime wear-gated metrics (apply PMData wear rule after reading steps & sedentary)
            steps = pfloat(r.get('steps'))
            sed = pfloat(r.get('sedentary_minutes'))
            worn = (steps is not None and steps >= WORN_MIN_STEPS and (sed is None or sed < 1440))
            if worn:
                S['steps'][d] = steps
                if sed is not None:
                    S['sedentary'][d] = sed
                if (v := pfloat(r.get('lightly_active_minutes'))) is not None:
                    S['light'][d] = v
                m_act = pfloat(r.get('moderately_active_minutes'))
                v_act = pfloat(r.get('very_active_minutes'))
                if m_act is not None or v_act is not None:
                    S['exercise'][d] = (m_act or 0.0) + (v_act or 0.0)
                z1 = pfloat(r.get('minutes_in_default_zone_1'))
                z2 = pfloat(r.get('minutes_in_default_zone_2'))
                z3 = pfloat(r.get('minutes_in_default_zone_3'))
                if z1 is not None or z2 is not None or z3 is not None:
                    S['zone'][d] = (z1 or 0.0) + (z2 or 0.0) + (z3 or 0.0)
                if (v := pfloat(r.get('resting_hr'), positive_only=True)) is not None:
                    S['rhr'][d] = v
                if (v := pfloat(r.get('bpm'), positive_only=True)) is not None:
                    S['bpm'][d] = v

            # Overnight autonomic / respiratory / thermal / sleep (positive-only cleans Fitbit 0-sentinels)
            for key, col in [
                ('rmssd', 'rmssd'),
                ('nremhr', 'nremhr'),
                ('spo2', 'spo2'),
                ('resp_rate', 'full_sleep_breathing_rate'),
                ('temp_night', 'nightly_temperature'),
                ('sleep_dur', 'minutesAsleep'),
                ('sleep_eff', 'sleep_efficiency'),
                ('sleep_deep', 'sleep_deep_ratio'),
                ('sleep_rem', 'sleep_rem_ratio'),
                ('stress_score', 'stress_score'),
            ]:
                if (v := pfloat(r.get(col), positive_only=True)) is not None:
                    S[key][d] = v

            # Daily EMA mood indicators (0/1)
            for key, col in [
                ('happy', 'HAPPY'),
                ('tired', 'TIRED'),
                ('tense', 'TENSE/ANXIOUS'),
                ('rested', 'RESTED/RELAXED'),
            ]:
                if (v := pfloat(r.get(col), positive_only=False)) is not None:
                    S[key][d] = v
    return per_user


def to_matrix(S):
    ds = sorted({d for v in S.values() for d in v})
    if not ds:
        return [], np.empty((0, len(METRICS))), np.empty((0, len(METRICS))), np.empty(0, int)
    d0, d1 = date.fromisoformat(ds[0]), date.fromisoformat(ds[-1])
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    idx = {d.isoformat(): i for i, d in enumerate(days)}
    RAW = np.full((len(days), len(METRICS)), np.nan)
    for j, k in enumerate(METRICS):
        for d, v in S.get(k, {}).items():
            if d in idx:
                RAW[idx[d], j] = v
    Z = np.stack([zscore(RAW[:, j]) for j in range(len(METRICS))], 1)
    wd = np.array([d.weekday() for d in days])
    return days, RAW, Z, wd


# ------------------------------------------------------------------ per-pair, per-participant
def pair_unit(Z, wd, a, b, lag):
    ia, ib, isteps = METRICS.index(a), METRICS.index(b), METRICS.index('steps')
    n = len(wd)
    if n <= lag:
        return None
    WD = np.stack([(wd == k).astype(float) for k in range(6)], 1)
    xa = Z[:n - lag, ia]
    yb = Z[lag:, ib]
    ctrl = [WD[lag:]]
    if 'steps' not in (a, b):
        ctrl.append(Z[lag:, isteps:isteps + 1])
    if lag:
        ctrl.append(Z[:n - 1, ib:ib + 1])
    C = np.column_stack(ctrl)
    ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(1)
    m = int(ok.sum())
    if m < MIN_DAYS:
        return None
    if np.std(xa[ok]) == 0 or np.std(yb[ok]) == 0:
        return None
    r, ex, ey = partial_rank(xa[ok], yb[ok], C[ok])
    if not np.isfinite(r):
        return None
    h = m // 2
    r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
    r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
    if not (np.isfinite(r1) and np.isfinite(r2)):
        return None
    return dict(n=m, k=C.shape[1], r=r, cc=circ_corr(ex, ey), r1=r1, r2=r2)


def pooled_test(units):
    w = np.array([u['n'] - 3 - u['k'] for u in units], float)
    zs = np.arctanh(np.clip([u['r'] for u in units], -0.999, 0.999))
    obs = float(np.sum(w * zs) / np.sum(w))
    null = np.zeros(N_PERM)
    for u, wi in zip(units, w):
        n = u['n']
        ms = max(MIN_SHIFT, n // 10)
        sh = rng.integers(ms, n - ms + 1, N_PERM)
        null += wi * np.arctanh(np.clip(u['cc'][sh], -0.999, 0.999))
    null /= np.sum(w)
    p = (int(np.sum(np.abs(null) >= abs(obs) - 1e-12)) + 1) / (N_PERM + 1)
    half = lambda key: float(np.tanh(np.sum(w * np.arctanh(np.clip([u[key] for u in units], -0.999, 0.999))) / np.sum(w)))
    re = random_effects(zs, 1 / np.sqrt(w))
    return dict(
        rho=float(np.tanh(obs)), p=p,
        rho_half1=half('r1'), rho_half2=half('r2'),
        k=len(units), n_days=int(sum(u['n'] for u in units)),
        re_rho=re['rho'], tau2=re['tau2'], I2=re['I2'],
        per_participant=[round(u['r'], 4) for u in units],
    )


def main(csv_path: str, outdir: str):
    per_user = load_all_participants(csv_path)
    parts = sorted(per_user.keys())
    P = {p: to_matrix(per_user[p]) for p in parts}

    R = dict(
        dataset='LifeSnaps (Yfantidou et al., Scientific Data 2022), Zenodo 10.5281/zenodo.7229547, CC BY 4.0',
        irb='Aristotle University of Thessaloniki IRB, Protocol 43661/2021',
        n_participants_total=len(parts),
        rules=dict(min_days=MIN_DAYS, min_participants=MIN_PARTICIPANTS, n_perm=N_PERM,
                   min_shift=MIN_SHIFT, worn_min_steps=WORN_MIN_STEPS),
        metrics_by_family={fam: [m for m, f in FAMILY.items() if f == fam] for fam in dict.fromkeys(FAMILY.values())},
    )

    # Coverage summary per metric
    cov_metric = {}
    for j, m in enumerate(METRICS):
        n_raw = [int(np.sum(~np.isnan(P[p][1][:, j]))) for p in parts]
        n_z = [int(np.sum(~np.isnan(P[p][2][:, j]))) for p in parts]
        cov_metric[m] = dict(
            participants_any=int(sum(v > 0 for v in n_raw)),
            participants_z40=int(sum(v >= MIN_DAYS for v in n_z)),
            total_raw_days=int(sum(n_raw)),
            total_z_days=int(sum(n_z)),
        )
    R['metric_coverage'] = cov_metric

    # ---------------- screen
    tests = []
    for a, b in itertools.permutations(METRICS, 2):
        for lag in (0, 1):
            if lag == 0 and METRICS.index(a) > METRICS.index(b):
                continue
            units = [u for p in parts if (u := pair_unit(P[p][2], P[p][3], a, b, lag)) is not None]
            if len(units) < MIN_PARTICIPANTS:
                continue
            t = pooled_test(units)
            t.update(x=a, y=b, lag=lag, category=category(a, b))
            tests.append(t)

    fdr = bh([t['p'] for t in tests])
    for t, f in zip(tests, fdr):
        t['fdr'] = bool(f)
        t['stable'] = bool(
            f and abs(t['rho']) >= 0.10
            and np.sign(t['rho_half1']) == np.sign(t['rho_half2'])
            and min(abs(t['rho_half1']), abs(t['rho_half2'])) >= 0.05
        )
    st = [t for t in tests if t['stable']]
    cats = collections.Counter(t['category'] for t in st)
    cross = [t for t in st if t['category'] != 'same_domain']
    other_cross = [t for t in st if t['category'] == 'other_cross']
    spo2_cross = [t for t in cross if 'spo2' in (t['x'], t['y'])]
    stress_def = [t for t in st if t['category'] == 'definitional' and 'stress_score' in (t['x'], t['y'])]

    # Count distinct participants contributing to >= 1 test
    contributing = set()
    for a, b in itertools.permutations(METRICS, 2):
        for lag in (0, 1):
            if lag == 0 and METRICS.index(a) > METRICS.index(b):
                continue
            for p in parts:
                if pair_unit(P[p][2], P[p][3], a, b, lag) is not None:
                    contributing.add(p)

    R['screen'] = dict(
        n_metrics=len(METRICS),
        n_participants_contributing=len(contributing),
        n_tests=len(tests),
        n_fdr=int(fdr.sum()),
        n_stable=len(st),
        categories=dict(cats),
        n_cross=len(cross),
        n_other_cross=len(other_cross),
        n_stress_score_definitional=len(stress_def),
        n_spo2_cross_survivors=len(spo2_cross),
        share_definitional_or_contextual=(
            sum(t['category'] in ('definitional', 'contextual') for t in cross) / len(cross)
        ) if cross else None,
        stable=sorted(st, key=lambda d: -abs(d['rho'])),
    )

    # ---------------- naive pooled & per-person raw Spearman/Pearson comparisons
    naive_pooled = []
    naive_within_p = []
    for t in tests:
        a, b, lag = t['x'], t['y'], t['lag']
        ia, ib = METRICS.index(a), METRICS.index(b)
        xs, ys = [], []
        for p in parts:
            RAW = P[p][1]
            n = len(RAW)
            if n <= lag:
                continue
            x = RAW[:n - lag, ia]
            y = RAW[lag:, ib]
            ok = ~np.isnan(x) & ~np.isnan(y)
            if ok.sum():
                xs.append(x[ok])
                ys.append(y[ok])
            if ok.sum() >= MIN_DAYS and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                naive_within_p.append(pearsonr(x[ok], y[ok])[1])
        X, Y = np.concatenate(xs), np.concatenate(ys)
        naive_pooled.append(spearmanr(X, Y)[1] if len(X) > 10 and np.std(X) > 0 and np.std(Y) > 0 else 1.0)
    naive_pooled = np.nan_to_num(np.array(naive_pooled), nan=1.0)
    naive_within_p = np.nan_to_num(np.array(naive_within_p), nan=1.0)
    n_raw_bh = int(bh(naive_pooled).sum())
    R['naive'] = dict(
        pooled_raw_p05=int(np.sum(naive_pooled < 0.05)),
        pooled_raw_bh=n_raw_bh,
        raw_hits_removed_pct=round((1.0 - len(st) / n_raw_bh) * 100.0, 1) if n_raw_bh else None,
        within_raw_tests=len(naive_within_p),
        within_raw_p05_share=float(np.mean(naive_within_p < 0.05)),
    )

    # ---------------- positive controls
    pcs = []
    for c in POSITIVE_CONTROLS:
        t = next((t for t in tests if t['x'] == c['x'] and t['y'] == c['y'] and t['lag'] == c['lag']), None)
        if t is None and c['lag'] == 0:
            t = next((t for t in tests if t['x'] == c['y'] and t['y'] == c['x'] and t['lag'] == 0), None)
        pcs.append(dict(
            c, found=t is not None,
            **({k: t[k] for k in ('rho', 'p', 'fdr', 'stable', 'k', 'n_days', 're_rho', 'I2', 'rho_half1', 'rho_half2')} if t else {}),
            direction_ok=(np.sign(t['rho']) == c['expected']) if t else None,
        ))
    R['positive_controls'] = pcs

    # ---------------- weekend effect (descriptive, matching PMData)
    wk = {}
    for k in ('rhr', 'rmssd', 'nremhr', 'steps', 'sleep_dur', 'stress_score', 'tired', 'rested'):
        j = METRICS.index(k)
        diffs = []
        for p in parts:
            days, RAW, Z, wd = P[p]
            if len(wd) == 0:
                continue
            z = Z[:, j]
            we = (wd >= 5) & ~np.isnan(z)
            wkd = (wd < 5) & ~np.isnan(z)
            if we.sum() >= 8 and wkd.sum() >= 20:
                diffs.append(float(np.mean(z[we]) - np.mean(z[wkd])))
        wk[k] = dict(
            k=len(diffs),
            mean_diff_z=float(np.mean(diffs)) if diffs else None,
            p_wilcoxon=float(wilcoxon(diffs).pvalue) if len(diffs) >= 5 else None,
        )
    R['weekend'] = wk

    os.makedirs(outdir, exist_ok=True)
    with open(f'{outdir}/lifesnaps_results.json', 'w', encoding='utf-8') as f:
        json.dump(R, f, indent=1, default=float)
    with open(f'{outdir}/lifesnaps_figdata.pkl', 'wb') as f:
        pickle.dump(dict(tests=tests, naive_pooled=naive_pooled), f)

    # Concise console summary
    print('=== LIFESNAPS SCREENING SUMMARY ===')
    print(f"Participants: {len(parts)} total, {len(contributing)} contributing to >=1 test")
    print(f"Testable pair-lags: {len(tests)}")
    print(f"Naive pooled raw Spearman p<0.05: {R['naive']['pooled_raw_p05']}, BH-FDR: {R['naive']['pooled_raw_bh']}")
    print(f"wearscreen BH-FDR: {R['screen']['n_fdr']}, stable: {R['screen']['n_stable']} (removed {R['naive']['raw_hits_removed_pct']}% of raw BH hits)")
    print(f"Categories: {R['screen']['categories']}")
    print(f"stress_score definitional survivors: {R['screen']['n_stress_score_definitional']}")
    print(f"SpO2 cross-domain survivors: {R['screen']['n_spo2_cross_survivors']}")
    print('\n=== POSITIVE CONTROLS ===')
    for pc in pcs:
        print(f"  {pc['x']:12s} -> {pc['y']:10s} (lag={pc['lag']}, exp={pc['expected']:+d}, {pc['kind']:13s}) | "
              f"rho={pc.get('rho', np.nan):+.3f} (RE={pc.get('re_rho', np.nan):+.3f}) | k={pc.get('k')} | "
              f"p={pc.get('p', np.nan):.4f} | stable={pc.get('stable')} | dir_ok={pc.get('direction_ok')}")
    print('\n=== OTHER CROSS-DOMAIN SURVIVORS ===')
    for t in other_cross:
        print(f"  {t['x']:12s} -> {t['y']:12s} (lag={t['lag']}) | rho={t['rho']:+.3f} "
              f"({t['rho_half1']:+.2f}/{t['rho_half2']:+.2f}) | k={t['k']} | p={t['p']:.4f}")
    print('\n=== WEEKEND EFFECT ===')
    for k, v in wk.items():
        if v['mean_diff_z'] is not None:
            print(f"  {k:14s} | k={v['k']:2d} | diff_z={v['mean_diff_z']:+.3f} | p={v['p_wilcoxon']:.4f}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
