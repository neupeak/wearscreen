"""Replication of the within-person screen on an independent public dataset (PMData).

Usage: python pmdata_replication.py <pmdata_root> <outdir>
  <pmdata_root> contains p01 .. p16 (from https://osf.io/vx4bk, CC BY 4.0;
  Thambawita et al. 2020, doi:10.1145/3339825.3394926).

Writes <outdir>/pmdata_results.json and <outdir>/pmdata_figdata.pkl.  Seed is fixed.

PMData: 16 adults, Fitbit Versa 2, Nov 2019 - Mar 2020 (about 150 days each), plus daily self-reports
(PMSys wellness, training sessions) and a daily Google Forms log (fluid, alcohol).

Every rule below (metrics, families, definitional/contextual lists, positive controls, thresholds)
was written before any PMData values were analysed; only the file formats had been inspected.

Differences from the discovery screen, forced by the record length (about 150 days, not 7 years):
  * pairs need >= 40 overlapping days per participant and >= 5 contributing participants (not 300 days);
  * significance comes from a pooled circular-shift test: each participant's residual series is shifted
    independently, the participant correlations are averaged as Fisher z weighted by (n - 3 - k), and the
    observed pooled value is compared with 2000 shifted pools;
  * split-half stability is evaluated on the pooled estimate of each half.
Everything else is unchanged: 30-day within-person z (>= 7 prior days), rank partial correlation adjusting for
weekday (+ steps unless steps is in the pair, + the outcome's same-day value for next-day pairs), BH at q = 0.05,
|rho| >= 0.10 and the same sign with |rho| >= 0.05 in both halves.
"""
import sys, os, json, csv, math, pickle, itertools, collections
from datetime import date, datetime, timedelta
import numpy as np
from scipy.stats import rankdata, spearmanr, pearsonr, wilcoxon

SEED = 20261020
rng = np.random.default_rng(SEED)
MIN_DAYS, MIN_PARTICIPANTS, N_PERM, MIN_SHIFT = 40, 5, 2000, 7
WORN_MIN_STEPS = 500

FAMILY = dict(rhr='cardiac',
              steps='activity', exercise='activity', light='activity', sedentary='activity', zone='activity', load='activity',
              sleep_dur='sleep', sleep_eff='sleep', deep='sleep', sleep_score='sleep',
              fatigue='self_report', mood='self_report', readiness='self_report', sleep_quality='self_report',
              soreness='self_report', stress='self_report', sleep_h_self='self_report',
              fluid='intake', alcohol='intake')
METRICS = list(FAMILY)
# Couplings built into how the device or the questionnaire defines the metrics:
DEFINITIONAL = [
    ({'sleep_score'}, {'rhr'}),               # Fitbit sleep score's revitalization component uses sleeping heart rate
    ({'zone'}, {'rhr'}),                       # heart-rate zone minutes are time above fixed fractions of max HR
    ({'sedentary'}, {'sleep_dur', 'sleep_eff', 'deep', 'sleep_score'}),   # sedentary minutes exclude time asleep
    ({'sleep_h_self'}, {'sleep_dur', 'sleep_eff', 'deep', 'sleep_score'}),  # two instruments, same night
]
CONTEXTUAL = [({'fluid', 'alcohol'}, {'steps', 'exercise', 'light', 'sedentary', 'zone', 'load'})]
# Expected physiological directions checked whatever the screen says (not used to tune anything).
# PMSys items are coded so that a higher score is a better state (dataset paper: "4-5 are scores above normal";
# readiness 10 = "cannot feel any better"), so more soreness or fatigue is a LOWER score.
# DEVIATION, reported: the first run used expected=+1 for the two training-load controls, written on the
# assumption that higher = worse; only these two expected signs were changed after reading the scale definition.
POSITIVE_CONTROLS = [
    dict(x='alcohol', y='rhr', lag=1, expected=+1, why='alcohol raises next-night resting heart rate'),
    dict(x='load', y='soreness', lag=1, expected=-1, why='training load raises next-day soreness (lower score)'),
    dict(x='load', y='fatigue', lag=1, expected=-1, why='training load raises next-day fatigue (lower score)'),
    dict(x='sleep_dur', y='sleep_h_self', lag=0, expected=+1, why='device and self-reported sleep length agree'),
]


def category(a, b):
    if FAMILY[a] == FAMILY[b]: return 'same_domain'
    pair = {a, b}
    for x, y in DEFINITIONAL:
        if pair & x and pair & y: return 'definitional'
    for x, y in CONTEXTUAL:
        if pair & x and pair & y: return 'contextual'
    return 'other_cross'


# ------------------------------------------------------------------ helpers (identical to analysis.py / simulation.py)
def resid(y, X):
    X = np.column_stack([np.ones(len(y)), X]); beta, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ beta


def partial_rank(x, y, C):
    ex, ey = resid(rankdata(x), C), resid(rankdata(y), C)
    return float(np.corrcoef(ex, ey)[0, 1]), ex, ey


def circ_corr(ex, ey):
    n = len(ex)
    return np.fft.irfft(np.conj(np.fft.rfft(ex)) * np.fft.rfft(ey), n) / (np.linalg.norm(ex) * np.linalg.norm(ey))


def zscore(x):
    v = np.nan_to_num(x); c = (~np.isnan(x)).astype(float)
    cs = np.concatenate([[0], np.cumsum(v)]); cq = np.concatenate([[0], np.cumsum(v * v)]); cc = np.concatenate([[0], np.cumsum(c)])
    i = np.arange(len(x)); lo = np.maximum(0, i - 30)
    n = cc[i] - cc[lo]; s = cs[i] - cs[lo]; q = cq[i] - cq[lo]
    with np.errstate(all='ignore'):
        m = s / n; sd = np.sqrt(np.maximum(q / n - m * m, 0)); z = (x - m) / sd
    z[(n < 7) | ~(sd > 1e-9) | np.isnan(x)] = np.nan
    return z


def bh(p, q=0.05):
    p = np.asarray(p); m = len(p); order = np.argsort(p); passed = np.zeros(m, bool)
    kmax = max([k for k in range(m) if p[order[k]] <= (k + 1) / m * q], default=-1)
    passed[order[:kmax + 1]] = True; return passed


def random_effects(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float); k = len(est)
    w = 1 / se ** 2; fe = np.sum(w * est) / np.sum(w)
    q = float(np.sum(w * (est - fe) ** 2)); c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    return dict(rho=float(np.tanh(np.sum(ws * est) / np.sum(ws))), tau2=tau2, I2=max(0.0, (q - (k - 1)) / q) if k > 1 and q > 0 else 0.0)


# ------------------------------------------------------------------ loading
def jload(path):
    return json.load(open(path)) if os.path.exists(path) else []


def load_participant(pdir):
    f = os.path.join(pdir, 'fitbit'); S = collections.defaultdict(dict)
    st = collections.defaultdict(float)
    for r in jload(f'{f}/steps.json'): st[r['dateTime'][:10]] += float(r['value'])
    S['steps'] = dict(st)
    for r in jload(f'{f}/resting_heart_rate.json'):
        v = r['value'].get('value')
        if v and v > 0: S['rhr'][r['dateTime'][:10]] = float(v)
    act = {}
    for name in ('sedentary', 'lightly_active', 'moderately_active', 'very_active'):
        act[name] = {r['dateTime'][:10]: float(r['value']) for r in jload(f'{f}/{name}_minutes.json')}
    S['sedentary'] = act['sedentary']; S['light'] = act['lightly_active']
    S['exercise'] = {d: act['moderately_active'].get(d, 0) + v for d, v in act['very_active'].items()}
    for r in jload(f'{f}/time_in_heart_rate_zones.json'):
        z = r['value']['valuesInZones']
        S['zone'][r['dateTime'][:10]] = sum(v for k, v in z.items() if k.startswith('IN_DEFAULT_ZONE'))
    main = {}
    for r in jload(f'{f}/sleep.json'):
        if r.get('mainSleep', r.get('isMainSleep', True)) is False: continue
        d = r['dateOfSleep']
        if d not in main or r['minutesAsleep'] > main[d]['minutesAsleep']: main[d] = r
    for d, r in main.items():
        S['sleep_dur'][d] = float(r['minutesAsleep']); S['sleep_eff'][d] = float(r['efficiency'])
        deep = r.get('levels', {}).get('summary', {}).get('deep')
        if deep: S['deep'][d] = float(deep['minutes'])
    if os.path.exists(f'{f}/sleep_score.csv'):
        for r in csv.DictReader(open(f'{f}/sleep_score.csv')):
            S['sleep_score'][r['timestamp'][:10]] = float(r['overall_score'])
    # wear: device metrics only on days with >= WORN_MIN_STEPS steps and sedentary < 1440
    worn = {d for d, v in S['steps'].items() if v >= WORN_MIN_STEPS and S['sedentary'].get(d, 0) < 1440}
    for k in ('steps', 'rhr', 'sedentary', 'light', 'exercise', 'zone'):
        S[k] = {d: v for d, v in S[k].items() if d in worn}
    # self-reports
    wpath = os.path.join(pdir, 'pmsys', 'wellness.csv'); wdays = set()
    if os.path.exists(wpath):
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in csv.DictReader(open(wpath)):
            d = r['effective_time_frame'][:10]; wdays.add(d)
            for k, src in [('fatigue', 'fatigue'), ('mood', 'mood'), ('readiness', 'readiness'), ('sleep_quality', 'sleep_quality'),
                           ('soreness', 'soreness'), ('stress', 'stress'), ('sleep_h_self', 'sleep_duration_h')]:
                try: acc[k][d].append(float(r[src]))
                except (ValueError, KeyError): pass
        for k, dd in acc.items(): S[k] = {d: float(np.mean(v)) for d, v in dd.items()}
    spath = os.path.join(pdir, 'pmsys', 'srpe.csv'); load = collections.defaultdict(float)
    if os.path.exists(spath):
        for r in csv.DictReader(open(spath)):
            try: load[r['end_date_time'][:10]] += float(r['perceived_exertion']) * float(r['duration_min'])
            except ValueError: pass
    S['load'] = {d: load.get(d, 0.0) for d in wdays | set(load)}     # a reporting day without a session is load 0
    gpath = os.path.join(pdir, 'googledocs', 'reporting.csv')
    if os.path.exists(gpath):
        for r in csv.DictReader(open(gpath)):
            try: d = datetime.strptime(r['date'], '%d/%m/%Y').date().isoformat()
            except ValueError: continue
            try: S['fluid'][d] = float(r['glasses_of_fluid'])
            except ValueError: pass
            if r.get('alcohol_consumed') in ('Yes', 'No'): S['alcohol'][d] = 1.0 if r['alcohol_consumed'] == 'Yes' else 0.0
    return S


def to_matrix(S):
    ds = sorted({d for v in S.values() for d in v})
    d0, d1 = date.fromisoformat(ds[0]), date.fromisoformat(ds[-1])
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]; idx = {d.isoformat(): i for i, d in enumerate(days)}
    RAW = np.full((len(days), len(METRICS)), np.nan)
    for j, k in enumerate(METRICS):
        for d, v in S.get(k, {}).items():
            if d in idx: RAW[idx[d], j] = v
    Z = np.stack([zscore(RAW[:, j]) for j in range(len(METRICS))], 1)
    wd = np.array([d.weekday() for d in days])
    return days, RAW, Z, wd


# ------------------------------------------------------------------ per-pair, per-participant
def pair_unit(Z, wd, a, b, lag):
    ia, ib, isteps = METRICS.index(a), METRICS.index(b), METRICS.index('steps'); n = len(wd)
    WD = np.stack([(wd == k).astype(float) for k in range(6)], 1)
    xa = Z[:n - lag, ia]; yb = Z[lag:, ib]; ctrl = [WD[lag:]]
    if 'steps' not in (a, b): ctrl.append(Z[lag:, isteps:isteps + 1])
    if lag: ctrl.append(Z[:n - 1, ib:ib + 1])
    C = np.column_stack(ctrl); ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(1)
    m = int(ok.sum())
    if m < MIN_DAYS: return None
    if np.std(xa[ok]) == 0 or np.std(yb[ok]) == 0: return None
    r, ex, ey = partial_rank(xa[ok], yb[ok], C[ok])
    if not np.isfinite(r): return None
    h = m // 2
    return dict(n=m, k=C.shape[1], r=r, cc=circ_corr(ex, ey),
                r1=float(np.corrcoef(ex[:h], ey[:h])[0, 1]), r2=float(np.corrcoef(ex[h:], ey[h:])[0, 1]))


def pooled_test(units):
    w = np.array([u['n'] - 3 - u['k'] for u in units], float)
    zs = np.arctanh(np.clip([u['r'] for u in units], -0.999, 0.999))
    obs = float(np.sum(w * zs) / np.sum(w))
    null = np.zeros(N_PERM)
    for u, wi in zip(units, w):
        n = u['n']; ms = max(MIN_SHIFT, n // 10)
        sh = rng.integers(ms, n - ms + 1, N_PERM)
        null += wi * np.arctanh(np.clip(u['cc'][sh], -0.999, 0.999))
    null /= np.sum(w)
    p = (int(np.sum(np.abs(null) >= abs(obs) - 1e-12)) + 1) / (N_PERM + 1)
    half = lambda key: float(np.tanh(np.sum(w * np.arctanh(np.clip([u[key] for u in units], -0.999, 0.999))) / np.sum(w)))
    re = random_effects(zs, 1 / np.sqrt(w))
    return dict(rho=float(np.tanh(obs)), p=p, rho_half1=half('r1'), rho_half2=half('r2'), k=len(units),
                n_days=int(sum(u['n'] for u in units)), re_rho=re['rho'], tau2=re['tau2'], I2=re['I2'],
                per_participant=[round(u['r'], 4) for u in units])


def main(root, outdir):
    parts = sorted(p for p in os.listdir(root) if p.startswith('p') and os.path.isdir(os.path.join(root, p)))
    P = {}
    for p in parts:
        S = load_participant(os.path.join(root, p)); P[p] = to_matrix(S)
    R = dict(dataset='PMData (Thambawita et al. 2020), CC BY 4.0', participants=parts, rules=dict(
        min_days=MIN_DAYS, min_participants=MIN_PARTICIPANTS, n_perm=N_PERM, min_shift=MIN_SHIFT, worn_min_steps=WORN_MIN_STEPS))
    R['coverage'] = {p: dict(first=str(d[0][0]), last=str(d[0][-1]), calendar_days=len(d[0]),
                             present={k: int(np.sum(~np.isnan(d[1][:, j]))) for j, k in enumerate(METRICS)},
                             z_days={k: int(np.sum(~np.isnan(d[2][:, j]))) for j, k in enumerate(METRICS)}) for p, d in P.items()}

    # ---------------- the screen
    tests = []
    for a, b in itertools.permutations(METRICS, 2):
        for lag in (0, 1):
            if lag == 0 and METRICS.index(a) > METRICS.index(b): continue
            units = [u for p in parts if (u := pair_unit(P[p][2], P[p][3], a, b, lag)) is not None]
            if len(units) < MIN_PARTICIPANTS: continue
            t = pooled_test(units); t.update(x=a, y=b, lag=lag, category=category(a, b)); tests.append(t)
    fdr = bh([t['p'] for t in tests])
    for t, f in zip(tests, fdr):
        t['fdr'] = bool(f)
        t['stable'] = bool(f and abs(t['rho']) >= 0.10 and np.sign(t['rho_half1']) == np.sign(t['rho_half2'])
                           and min(abs(t['rho_half1']), abs(t['rho_half2'])) >= 0.05)
    st = [t for t in tests if t['stable']]
    cats = collections.Counter(t['category'] for t in st)
    cross = [t for t in st if t['category'] != 'same_domain']
    R['screen'] = dict(n_metrics=len(METRICS), n_tests=len(tests), n_fdr=int(fdr.sum()), n_stable=len(st),
                       categories=dict(cats), n_cross=len(cross),
                       share_definitional_or_contextual=(sum(t['category'] in ('definitional', 'contextual') for t in cross) / len(cross)) if cross else None,
                       stable=[{k: v for k, v in t.items()} for t in st])

    # ---------------- naive comparisons on the same pairs
    naive_pooled, naive_within = [], []
    for t in tests:
        a, b, lag = t['x'], t['y'], t['lag']; ia, ib = METRICS.index(a), METRICS.index(b)
        xs, ys = [], []
        for p in parts:
            RAW = P[p][1]; n = len(RAW); x = RAW[:n - lag, ia]; y = RAW[lag:, ib]; ok = ~np.isnan(x) & ~np.isnan(y)
            xs.append(x[ok]); ys.append(y[ok])
            if ok.sum() >= MIN_DAYS and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                naive_within.append(pearsonr(x[ok], y[ok])[1])
        X, Y = np.concatenate(xs), np.concatenate(ys)
        naive_pooled.append(spearmanr(X, Y)[1] if len(X) > 10 and np.std(X) > 0 and np.std(Y) > 0 else 1.0)
    naive_pooled = np.nan_to_num(np.array(naive_pooled), nan=1.0); naive_within = np.nan_to_num(np.array(naive_within), nan=1.0)
    R['naive'] = dict(pooled_raw_p05=int(np.sum(naive_pooled < 0.05)), pooled_raw_bh=int(bh(naive_pooled).sum()),
                      within_raw_tests=len(naive_within), within_raw_p05_share=float(np.mean(naive_within < 0.05)))

    # ---------------- positive controls
    pcs = []
    for c in POSITIVE_CONTROLS:
        t = next((t for t in tests if t['x'] == c['x'] and t['y'] == c['y'] and t['lag'] == c['lag']), None)
        if t is None:
            t = next((t for t in tests if t['x'] == c['y'] and t['y'] == c['x'] and t['lag'] == c['lag'] == 0), None)
        pcs.append(dict(c, found=t is not None, **({k: t[k] for k in ('rho', 'p', 'fdr', 'stable', 'k', 're_rho', 'I2')} if t else {}),
                        direction_ok=(np.sign(t['rho']) == c['expected']) if t else None))
    R['positive_controls'] = pcs
    R['deviations'] = ['Expected sign of the two training-load positive controls changed from +1 to -1 after reading the PMSys '
                       'scale direction (higher = better). No other rule was changed after results were seen.']

    # ---------------- weekend effect (descriptive)
    wk = {}
    for k in ('rhr', 'steps', 'sleep_dur', 'stress'):
        j = METRICS.index(k); diffs = []
        for p in parts:
            days, RAW, Z, wd = P[p]; z = Z[:, j]; we = (wd >= 5) & ~np.isnan(z); wkd = (wd < 5) & ~np.isnan(z)
            if we.sum() >= 8 and wkd.sum() >= 20: diffs.append(float(np.mean(z[we]) - np.mean(z[wkd])))
        wk[k] = dict(k=len(diffs), mean_diff_z=float(np.mean(diffs)) if diffs else None,
                     p_wilcoxon=float(wilcoxon(diffs).pvalue) if len(diffs) >= 5 else None)
    R['weekend'] = wk

    os.makedirs(outdir, exist_ok=True)
    json.dump(R, open(f'{outdir}/pmdata_results.json', 'w'), indent=1, default=float)
    pickle.dump(dict(tests=tests, naive_pooled=naive_pooled), open(f'{outdir}/pmdata_figdata.pkl', 'wb'))
    print(json.dumps({k: R[k] for k in ('screen', 'naive', 'positive_controls', 'weekend')}, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
